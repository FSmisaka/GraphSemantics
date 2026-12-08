import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from config.common import CHECKPOINTS, CONFIG, DATASETS
from config.experiments import CONFIG as EXP
from src.data.dataset import load_dataset, names
from src.data.perturb import cached_rewires, corrupt_features, graph_path
from src.io import environment, profile_argument, read_json, results_root, signature, write_json
from src.models.graphsage import mean_adjacency, neighbor_mean
from src.train.trainer import build_model, fit, inputs_for, propagation_history, seed_everything
from src.train.tune import MODELS, read_selection


@dataclass
class Run:
    config: dict
    data: object
    x: torch.Tensor
    edges: torch.Tensor

    def relative(self):
        c = self.config
        seed = "deterministic" if c["seed"] is None else f"seed_{c['seed']}"
        return Path(c["experiment"]) / c["dataset"] / c["variant"] / seed


def resolve(root, data, experiment, variant, model, seed, device, smoke=False, **versions):
    if smoke:
        params = MODELS[model].get("smoke", MODELS[model]["defaults"])
        protocol = CONFIG["smoke"]
        tuning_id = None
    else:
        protocol = read_selection(root, data, model)
        params, tuning_id = protocol["params"], protocol["protocol_id"]
    return {"experiment": experiment, "variant": variant, "dataset": data.dataset_name,
            "split": data.split_version, "dataset_version": data.dataset_version, "model": model,
            "seed": None if model == "lp" else seed, "deterministic": model == "lp",
            "epochs": protocol["epochs"], "patience": protocol["patience"],
            "params": params, "tuning_id": tuning_id, "environment": environment(device),
            "optimizer": None if model == "lp" else CONFIG["optimizer"], "smoke": smoke,
            "features": "original", "graph": "original", **versions}


def create_runs(root, data, experiment, models, seeds, device, lp_device=None, smoke=False, features=None, normalize_reference=False):
    x, edges = data.x, data.edge_index
    if experiment == "e11":
        for model in models:
            for seed in (None,) if model == "lp" else seeds:
                c = resolve(root, data, experiment, model, model, seed,
                            (lp_device or device) if model == "lp" else device, smoke)
                yield Run(c, data, x, edges)
    elif experiment == "e12":
        z = neighbor_mean(x, mean_adjacency(edges, data.num_nodes))
        for variant in EXP["ablation"]:
            features_x = torch.cat((torch.zeros_like(x) if variant == "neighbor" else x,
                                    torch.zeros_like(z) if variant == "self" else z), dim=1)
            for seed in seeds:
                c = resolve(root, data, experiment, variant, "mlp", seed, device,
                            features=f"one-hop-{variant}")
                yield Run(c, data, features_x, edges)
    elif experiment == "e22":
        for seed in seeds:
            perturb_seed = seed + EXP["rewire"]["seed_offset"]
            for r, graph, info in cached_rewires(root, data, perturb_seed):
                if r == 0:
                    continue
                c = resolve(root, data, experiment, f"graphsage-r{r:g}", "graphsage", seed,
                            device, graph="degree-preserving-rewire-v1", perturbation=info)
                yield Run(c, data, x, graph)
    elif experiment == "e32":
        assert data.dataset_name == "history"
        path = Path(features).resolve() if features else root / "features/history/qwen3-embedding-0.6b-768.pt"
        meta = read_json(path.with_suffix(".json"))
        assert meta["dataset_version"] == data.dataset_version
        payload = torch.load(path, weights_only=True)
        assert torch.equal(payload["node_id"], data.node_id)
        matrix = payload["x"]
        assert matrix.shape == x.shape and matrix.dtype == torch.float32 and torch.isfinite(matrix).all()
        for model in ("mlp", "graphsage"):
            for seed in seeds:
                c = resolve(root, data, experiment, f"{model}-qwen", model, seed, device,
                            features=path.stem, embedding_id=meta["embedding_id"],
                            embedding_file=str(path.relative_to(root)) if path.is_relative_to(root) else str(path))
                yield Run(c, data, matrix, edges)
        if normalize_reference:
            normalized = torch.nn.functional.normalize(x, dim=1)
            for model in ("mlp", "graphsage"):
                for seed in seeds:
                    c = resolve(root, data, experiment, f"{model}-roberta-normalized", model, seed, device,
                                features="original-l2-normalized")
                    yield Run(c, data, normalized, edges)
    else:
        assert data.dataset_name in EXP["noise"]["datasets"]
        for seed in seeds:
            for strength in EXP["noise"]["strengths"]:
                perturb_seed = seed + EXP["noise"]["seed_offset"]
                matrix = corrupt_features(x, data.train_mask, strength, perturb_seed)
                for model in ("mlp", "graphsage"):
                    c = resolve(root, data, experiment, f"{model}-noise{strength:g}", model, seed,
                                device, features="standardized-gaussian-mix-v1",
                                perturbation={"strength": strength, "seed": perturb_seed})
                    yield Run(c, data, matrix, edges)


def restore_inputs(root, data, config):
    graph, x = data.edge_index, data.x
    experiment = config["experiment"]
    if experiment == "e12":
        z = neighbor_mean(x, mean_adjacency(graph, data.num_nodes))
        variant = config["variant"]
        x = torch.cat((torch.zeros_like(x) if variant == "neighbor" else x,
                       torch.zeros_like(z) if variant == "self" else z), dim=1)
    if experiment == "e22":
        p = config["perturbation"]
        path = graph_path(root, data, p["seed"], p["strength"])
        assert read_json(path / "metadata.json") == p
        graph = torch.load(path / "edges.pt", weights_only=True)
    if config["features"] == "original-l2-normalized":
        x = torch.nn.functional.normalize(x, dim=1)
    elif experiment == "e32":
        path = root / config["embedding_file"]
        assert read_json(path.with_suffix(".json"))["embedding_id"] == config["embedding_id"]
        payload = torch.load(path, weights_only=True)
        assert torch.equal(payload["node_id"], data.node_id)
        x = payload["x"]
    if experiment == "e33":
        p = config["perturbation"]
        x = corrupt_features(x, data.train_mask, p["strength"], p["seed"])
    return x, graph


def run_training(run, root, checkpoint_root):
    config, data = run.config, run.data
    dest = root / run.relative()
    key = signature(config)
    config_path = dest / "config.json"
    trained_path = dest / "training.json"
    model_name, device = config["model"], config["environment"]["device"]
    path = checkpoint_root / run.relative() / "best.pt"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"{config_path} conflicts with requested configuration. Choose --profile.")
    if trained_path.exists() and (model_name == "lp" or path.exists()):
        assert read_json(trained_path)["config_id"] == key
        return
    write_json(config_path, config)
    if model_name == "lp":
        start = perf_counter()
        rows = propagation_history(data, config["params"]["alpha"], config["params"]["num_iters"], device)
        best = {"best_iteration": rows[-1]["iteration"], "training_seconds": perf_counter() - start,
                "validation": {k.removeprefix("val_"): v for k, v in rows[-1].items() if k.startswith("val_")}}
    else:
        seed_everything(config["seed"])
        model = build_model(model_name, run.x.shape[1], data.num_classes, config["params"]).to(device)
        inputs = inputs_for(model_name, run.x, run.edges, device)
        state, rows, best = fit(model, inputs, data, config)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"state": state, "config_id": key, "config": config}, tmp)
        tmp.replace(path)
    pd.DataFrame(rows).to_csv(dest / "history.csv", index=False)
    write_json(trained_path, {**best, "config_id": key})
    print(run.relative(), best, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="e11", choices=("e11", "e12", "e22", "e32", "e33"))
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    parser.add_argument("--model", default="all", choices=(*MODELS, "all"))
    parser.add_argument("--device", default=CONFIG["device"])
    parser.add_argument("--lp-device")
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    parser.add_argument("--features")
    parser.add_argument("--normalize-reference", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    profile_argument(parser)
    args = parser.parse_args()
    assert not args.smoke or args.experiment == "e11"
    assert not args.normalize_reference or args.experiment == "e32"
    assert len(set(args.seeds)) == len(args.seeds)
    torch.set_num_threads(CONFIG["cpu_threads"])
    root = results_root(args)
    ckpt = CHECKPOINTS / args.profile if args.profile else CHECKPOINTS
    if args.smoke:
        root /= "smoke"
        ckpt /= "smoke"
        args.seeds = (CONFIG["tuning_seed"],)
    datasets = names(args.dataset)
    if args.dataset == "all" and args.experiment in ("e32", "e33"):
        datasets = ("history",)
    for name in datasets:
        data = load_dataset(name)
        models = tuple(MODELS) if args.model == "all" else (args.model,)
        for run in create_runs(root, data, args.experiment, models, args.seeds, args.device, args.lp_device,
                               smoke=args.smoke, features=args.features,
                               normalize_reference=args.normalize_reference):
            run_training(run, root, ckpt)


if __name__ == "__main__":
    main()
