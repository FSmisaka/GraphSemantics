import argparse
import html
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch.nn import functional as F

from config.common import CONFIG, QWEN
from config.qwen3_classifier import CONFIG as CLS
from config.qwen3_embedding import CONFIG as EMB
from src.data.dataset import history_subset, load_dataset
from src.eval.metrics import classification_metrics
from src.io import environment, profile_argument, read_json, results_root, signature, write_json


def select_examples(data, examples_per_class):
    ids = []
    for label in range(data.num_classes):
        candidates = torch.where(data.train_mask & (data.y == label))[0]
        features = F.normalize(data.x[candidates], dim=1)
        sim = features @ features.mean(dim=0)
        order = torch.argsort(sim, descending=True, stable=True)
        assert len(candidates) >= examples_per_class
        ids.extend(candidates[order[:examples_per_class]].tolist())
    return ids


def parse_label(text, classes):
    stripped = re.sub(r"^\s*<think>\s*</think>", "", text, count=1)
    if re.fullmatch(r"\s*(0|[1-9][0-9]*)\s*", stripped):
        token = stripped.strip()
        if len(token) <= len(str(classes - 1)) and int(token) < classes:
            return int(token)
    return -1


def build_prompt(tokenizer, data, node_id, strategy, example_ids, config):
    names = data.label_names
    assert set(names) == set(config["definitions"])
    catalog = "\n".join(
        f"{i}. {label}" + (f' — {config["definitions"][label]}' if strategy != "zero" else "")
        for i, label in enumerate(names)
    )
    example_ids = example_ids if strategy == "fewshot" else ()
    assert all(data.train_mask[i] for i in example_ids)
    ids = [*example_ids, node_id]
    budgets = [config["example_description_tokens"]] * len(example_ids) + [config["description_tokens"]]
    encoded_descriptions = [
        tokenizer.encode(data.description[i], add_special_tokens=False)[:budget]
        for i, budget in zip(ids, budgets)
    ]

    def book(i, tokens):
        title = html.escape(data.title[i], quote=False)
        desc = html.escape(tokenizer.decode(tokens, skip_special_tokens=True), quote=False)
        return f"<book>\nTitle: {title}\nDescription: {desc}\n</book>"

    while True:
        context = [config["instruction"], catalog]
        for i, tokens in zip(example_ids, encoded_descriptions):
            context.append(f"{book(i, tokens)}\nCategory: {int(data.y[i])}")
        context.append(f"{book(node_id, encoded_descriptions[-1])}\nCategory:")
        messages = [{"role": "user", "content": "\n\n".join(context)}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=config["thinking"],
        )
        length = len(tokenizer.encode(formatted, add_special_tokens=False))
        overflow = length + config["max_new_tokens"] - config["context_tokens"]
        if overflow <= 0:
            return formatted
        longest = max(encoded_descriptions, key=len)
        if not longest:
            raise ValueError("The complete titles and catalog exceed the context budget")
        del longest[max(0, len(longest) - overflow):]


def fixed_ids(path, ids):
    listing = np.asarray(ids, dtype=int).tolist()
    if path.exists() and read_json(path) != listing:
        raise ValueError(f"Frozen IDs differ at {path}. Choose a separate --profile.")
    write_json(path, listing)


def existing_config(path, config):
    if path.exists() and read_json(path) != config:
        raise ValueError(f"Configuration differs at {path}. Choose a separate --profile.")
    write_json(path, config)


def peak_memory(device):
    if torch.device(device).type == "cuda":
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    if torch.device(device).type == "mps":
        return {"mps_driver_allocated_bytes_after": torch.mps.driver_allocated_memory()}
    return {}


def prediction_metrics(data, frame):
    stats = classification_metrics(data.y.numpy()[frame.node_id.to_numpy()],
                                   frame.y_pred, data.num_classes)
    return {**stats, "mean_input_tokens": float(frame.input_tokens.mean()),
            "mean_output_tokens": float(frame.output_tokens.mean())}


def run_classification(root, data, args, spec, model_path):
    from src.models.qwen3_classifier import Qwen3Classifier

    out = root / "e31"
    smoke = args.smoke
    pipeline = {**spec, "strategies": list(spec["strategies"]),
                "model_candidates": list(spec["model_candidates"]),
                "dataset_version": data.dataset_version, "split_version": data.split_version,
                "environment": environment(args.device), "model_path": str(model_path),
                "parser": "single integer, fixed empty thinking prefix permitted"}
    modelspec = {
        k: pipeline[k] for k in (
            "model", "revision", "precision", "description_tokens", "example_description_tokens",
            "context_tokens", "max_new_tokens", "thinking", "examples_per_class", "instruction",
            "definitions", "do_sample", "min_shared_prefix", "parser", "dataset_version", "batch_size", "environment",
        )
    }
    key = signature(modelspec)
    plan = out / "classification_plan.json"
    test_size = args.subset_size
    if args.split == "test":
        frozen = read_json(plan)
        assert frozen["test_size"] == test_size and frozen["subset_seed"] == spec["subset_seed"]
        assert test_size is None or test_size >= spec["min_test_size"]
        selected = read_json(out / "selection.json")
        assert selected["model_config_id"] == key
        strategies = [selected["strategy"]]
        size = test_size
    else:
        if test_size is not None and test_size < spec["min_test_size"]:
            raise ValueError("The planned test subset must have at least 1000 nodes")
        existing_config(plan, {"test_size": test_size, "subset_seed": spec["subset_seed"]})
        strategies = list(spec["strategies"])
        size = spec["smoke_size"] if smoke else args.val_size
    ids = history_subset(args.split, size, spec["subset_seed"], data)
    fixed_ids(out / f"{args.split}_node_ids.json", ids)
    examples = select_examples(data, spec["examples_per_class"])
    write_json(out / "examples.json", [
        {"node_id": i, "label": int(data.y[i]), "category": data.label_names[data.y[i]]}
        for i in examples
    ])
    clf = Qwen3Classifier(model_path, args.device, spec["precision"], spec["max_new_tokens"],
                          spec["do_sample"], spec["min_shared_prefix"])
    summaries = []
    for strategy in strategies:
        dest = (out / "history" / "test") if args.split == "test" else (out / "history" / "val" / strategy)
        existing_config(dest / "config.json", {**pipeline, "model_config_id": key, "split": args.split,
                                               "strategy": strategy, "smoke": smoke, "n": len(ids),
                                               "example_ids": examples if strategy == "fewshot" else []})
        raw_path = dest / "outputs.jsonl"
        records = []
        if raw_path.exists():
            complete_bytes = 0
            with raw_path.open("r+b") as stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        stream.truncate(complete_bytes)
                        break
                    records.append(json.loads(line))
                    complete_bytes += len(line)
            assert [r["node_id"] for r in records] == ids[:len(records)].tolist()
        with raw_path.open("a", encoding="utf-8") as stream:
            for start in range(len(records), len(ids), spec["batch_size"]):
                batch = ids[start:start + spec["batch_size"]].tolist()
                prompts = [build_prompt(clf.tokenizer, data, node, strategy, examples, spec) for node in batch]
                t = perf_counter()
                generated = clf.generate(prompts)
                sec = (perf_counter() - t) / len(batch)
                for node, prompt, (output, n_in, n_out) in zip(batch, prompts, generated, strict=True):
                    label = parse_label(output, data.num_classes)
                    assert -1 <= label < data.num_classes
                    record = {"node_id": node, "prompt": prompt, "raw_output": output, "y_pred": label,
                              "valid": label != -1, "input_tokens": n_in, "output_tokens": n_out,
                              "inference_seconds": sec}
                    records.append(record)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                if start == 0 or len(records) == len(ids) or start // spec["batch_size"] % 20 == 0:
                    print(f"{args.split} {strategy}: {len(records)}/{len(ids)}, {sec:.3f} s/node",
                          peak_memory(args.device), flush=True)
        assert [r["node_id"] for r in records] == ids.tolist()
        frame = pd.DataFrame(records).drop(columns="prompt")
        frame.insert(1, "y_true", data.y.numpy()[ids])
        frame.to_csv(dest / "predictions.csv", index=False)
        stats = {"strategy": strategy, "split": args.split,
                 "scope": "subset" if size is not None else "full",
                 "inference_seconds": float(frame.inference_seconds.sum()),
                 **peak_memory(args.device), **prediction_metrics(data, frame)}
        write_json(dest / "metrics.json", stats)
        summaries.append(stats)
    if args.split == "val":
        pd.DataFrame(summaries).to_csv(out / "validation.csv", index=False)
        winner = max((s for s in summaries if s["strategy"] != "zero"), key=lambda s: s["accuracy"])
        write_json(out / "selection.json", {"strategy": winner["strategy"], "model_config_id": key,
                                            "validation": winner,
                                            "diagnostic_winner": max(summaries, key=lambda s: s["accuracy"])["strategy"]})


def extract_embeddings(root, data, args, spec, model_path):
    from src.models.qwen3_embedding import Qwen3Embedder

    name = spec["model"].split("/")[-1].lower()
    out = root / "features" / "history"
    base = out / f'{name}-{spec["dimensions"]}'
    protocol = {**spec, "environment": environment(args.device), "model_path": str(model_path),
                "dataset_version": data.dataset_version,
                "input_format": "Title: {title}\nDescription: {description}",
                "truncation": "right", "precision": spec["precision"], "smoke": args.smoke}
    key = signature(protocol)
    existing_config(Path(f"{base}.config.json"), protocol)
    tensor_path, metadata_path = Path(f"{base}.pt"), Path(f"{base}.json")
    if tensor_path.exists() and metadata_path.exists():
        assert read_json(metadata_path)["embedding_id"] == key
        return
    embedder = Qwen3Embedder(model_path, args.device, spec["precision"], spec["dimensions"],
                             spec["max_length"], spec["instruction"])
    ids = data.node_id[:spec["smoke_size"]] if args.smoke else data.node_id
    texts = [f"Title: {data.title[i]}\nDescription: {data.description[i]}" for i in ids.tolist()]
    cache = out / f"parts-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    chunk_size = spec["batch_size"] * spec["cache_batches"]
    parts, time_s = [], 0.0
    for start in range(0, len(ids), chunk_size):
        path = cache / f"{start}.pt"
        stop = min(len(ids), start + chunk_size)
        if path.exists():
            part = torch.load(path, weights_only=True)
            assert torch.equal(part["node_id"], ids[start:stop])
        else:
            start_t = perf_counter()
            input_ids = embedder.tokenize(texts[start:stop])
            order = list(range(len(input_ids)))
            pad_multiple = None
            if spec["bucket_lengths"]:
                order.sort(key=lambda i: len(input_ids[i]))
                pad_multiple = spec["length_bucket_multiple"]
            vectors = torch.empty((len(order), spec["dimensions"]), dtype=torch.float32)
            for offset in range(0, len(order), spec["batch_size"]):
                batch = order[offset:offset + spec["batch_size"]]
                vectors[batch] = embedder.encode_tokens([input_ids[i] for i in batch], pad_multiple)
            part = {"x": vectors, "node_id": ids[start:stop],
                    "inference_seconds": perf_counter() - start_t}
            tmp = path.with_suffix(".tmp")
            torch.save(part, tmp)
            tmp.replace(path)
            print(f"embed {stop}/{len(ids)} in {part['inference_seconds']:.2f} s",
                  peak_memory(args.device), flush=True)
        parts.append(part["x"])
        time_s += part["inference_seconds"]
    embedding = torch.cat(parts)
    assert embedding.shape == (len(ids), spec["dimensions"]) and embedding.dtype == torch.float32
    assert torch.isfinite(embedding).all() and torch.allclose(
        embedding.norm(dim=1), torch.ones(len(ids)), atol=1e-5, rtol=1e-5)
    tmp = tensor_path.with_suffix(".tmp")
    torch.save({"x": embedding, "node_id": ids}, tmp)
    tmp.replace(tensor_path)
    write_json(metadata_path, {**protocol, "embedding_id": key, "n": len(ids),
                               "inference_seconds": time_s, **peak_memory(args.device)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=("classify", "embed"))
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--device", default=CONFIG["device"])
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--bucket-lengths", action="store_true")
    parser.add_argument("--val-size", type=int, default=CLS["val_size"])
    parser.add_argument("--subset-size", type=int, help="Freeze this test size during validation and repeat at test")
    parser.add_argument("--smoke", action="store_true")
    profile_argument(parser)
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["cpu_threads"])
    root = results_root(args)
    if args.smoke:
        assert args.split == "val"
        root /= "smoke"
    spec = (CLS if args.task == "classify" else EMB).copy()
    if args.task == "embed" and args.bucket_lengths:
        spec["bucket_lengths"] = True
    model = args.model or spec["model"]
    revision = args.revision or spec.get("revisions", {}).get(model)
    if revision is None and model == spec["model"]:
        revision = spec["revision"]
    model_path = args.model_path or QWEN / model.split("/")[-1]
    assert model_path.is_dir(), f"Download {model} to {model_path} first"
    local_meta = model_path / ".cache/huggingface/download/config.json.metadata"
    if local_meta.is_file():
        actual_revision = local_meta.read_text().splitlines()[0]
        if revision and revision != actual_revision:
            raise ValueError(f"Downloaded configuration revision {actual_revision} differs from {revision}")
        revision = actual_revision
    if not revision:
        raise ValueError("Specify the downloaded Hugging Face commit with --revision")
    spec.update(model=model, revision=revision,
                precision=args.dtype or spec["devices"][torch.device(args.device).type],
                batch_size=args.batch_size or spec["batch_size"])
    if args.max_length:
        spec["description_tokens" if args.task == "classify" else "max_length"] = args.max_length
    data = load_dataset("history")
    execute = run_classification if args.task == "classify" else extract_embeddings
    QWEN.mkdir(exist_ok=True)
    with FileLock(QWEN / ".inference.lock"):
        execute(root, data, args, spec, model_path)


if __name__ == "__main__":
    main()
