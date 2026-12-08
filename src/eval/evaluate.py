import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from config.common import CHECKPOINTS, CONFIG, DATASETS
from src.data.dataset import load_dataset, names
from src.eval.metrics import classification_metrics
from src.io import environment, profile_argument, read_json, results_root, signature, write_json
from src.models.lp import LabelPropagation
from src.train.run import restore_inputs
from src.train.trainer import build_model, inputs_for


@torch.inference_mode()
def predict(data, run_config, root, checkpoint, device):
    model_name, params = run_config["model"], run_config["params"]
    x, edges = restore_inputs(root, data, run_config)
    if model_name == "lp":
        y, train = data.y.to(device), data.train_mask.to(device)
        lp = LabelPropagation(**params)
        start = perf_counter()
        scores = lp(edges.to(device), y, train, data.num_classes)
        predicted, fallback = lp.labels(scores, y[train], data.num_classes)
        out = {"y_pred": predicted.cpu().numpy(), "fallback": fallback.cpu().numpy()}
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["config_id"] == signature(run_config)
        model = build_model(model_name, x.shape[1], data.num_classes, params).to(device)
        model.load_state_dict(state["state"])
        model.eval()
        inputs = inputs_for(model_name, x, edges, device)
        if torch.device(device).type == "mps":
            torch.mps.synchronize()
        elif torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        confidence, predicted = model(*inputs).softmax(dim=1).max(dim=1)
        out = {"y_pred": predicted.cpu().numpy(), "confidence": confidence.cpu().numpy()}
    return out, perf_counter() - start


def evaluate_split(data, prediction, split="test", ids=None):
    split_ids = data.node_id[data[f"{split}_mask"]].numpy()
    index = split_ids if ids is None else np.asarray(ids, dtype=int)
    assert len(np.unique(index)) == len(index) and np.isin(index, split_ids).all()
    frame = pd.DataFrame({"node_id": index, "y_true": data.y.numpy()[index],
                          **{key: value[index] for key, value in prediction.items()}})
    metrics = classification_metrics(frame.y_true, frame.y_pred, data.num_classes)
    if "fallback" in frame:
        metrics["fallback_rate"] = float(frame.fallback.mean())
    return frame, metrics


def evaluate_run(root, checkpoint_root, dest, data, device=None):
    config = read_json(dest / "config.json")
    trained = read_json(dest / "training.json")
    assert trained["config_id"] == signature(config)
    assert config["dataset_version"] == data.dataset_version
    device = device or config["environment"]["device"]
    checkpoint = checkpoint_root / dest.relative_to(root) / "best.pt"
    output, seconds = predict(data, config, root, checkpoint, device)
    frame, stats = evaluate_split(data, output)
    frame.to_csv(dest / "predictions.csv", index=False)
    write_json(dest / "metrics.json", {**trained, "test": stats, "split": "test", "scope": "full",
                                       "inference_seconds": seconds, "evaluation_environment": environment(device)})
    print(dest.relative_to(root), stats, flush=True)


def evaluate_matched(root, dest, data):
    path = root / "e31" / "test_node_ids.json"
    ids = read_json(path)
    assert np.isin(ids, data.node_id[data.test_mask]).all() and len(set(ids)) == len(ids)
    frame = pd.read_csv(dest / "predictions.csv").set_index("node_id")
    assert frame.index.is_unique
    frame = frame.loc[ids]
    assert np.array_equal(frame.y_true, data.y.numpy()[ids])
    scores = classification_metrics(frame.y_true, frame.y_pred, data.num_classes)
    if "fallback" in frame:
        scores["fallback_rate"] = float(frame.fallback.mean())
    frame.to_csv(dest / "predictions-matched.csv")
    write_json(dest / "metrics-matched.json", {"test": scores, "split": "test", "scope": "e31-matched",
                                              "node_ids": str(path.relative_to(root))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="e11", choices=("e11", "e12", "e22", "e32", "e33"))
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    parser.add_argument("--device")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    profile_argument(parser)
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["cpu_threads"])
    root = results_root(args)
    ckpt = CHECKPOINTS / args.profile if args.profile else CHECKPOINTS
    if args.smoke:
        root /= "smoke"
        ckpt /= "smoke"
    count = 0
    for name in names(args.dataset):
        runs = sorted((root / args.experiment / name).glob("*/*/training.json"))
        if not runs:
            continue
        data = load_dataset(name)
        for run in runs:
            dest = run.parent
            if args.matched:
                assert name == "history"
                evaluate_matched(root, dest, data)
            else:
                evaluate_run(root, ckpt, dest, data, args.device)
            count += 1
    if not count:
        raise FileNotFoundError(f"No completed training runs for {args.experiment}/{args.dataset}")


if __name__ == "__main__":
    main()
