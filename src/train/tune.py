import argparse
from time import perf_counter

import pandas as pd
import torch

from config import graphsage, lp, mlp
from config.common import CONFIG, DATASETS
from src.data.dataset import load_dataset, names
from src.io import environment, profile_argument, read_json, results_root, signature, write_json
from src.train.trainer import build_model, fit, inputs_for, propagation_history, seed_everything

MODELS = {"mlp": mlp.CONFIG, "lp": lp.CONFIG, "graphsage": graphsage.CONFIG}


def candidates(name, compact):
    spec = MODELS[name]
    default = spec["defaults"]
    yield default
    if name == "lp":
        for alpha in spec["search"]["alpha"]:
            for num_iters in spec["search"]["num_iters"]:
                option = {"alpha": alpha, "num_iters": num_iters}
                if option != default:
                    yield option
    else:
        axes = spec["compact_axes"] if compact else spec["search"]
        for key in axes:
            values = spec["search"][key]
            if compact:
                values = [next(v for v in values if v != default[key])]
            for value in values:
                if value != default[key]:
                    yield {**default, key: value}


def selection_path(root, dataset, model):
    return root / "tuning" / dataset / model / "selected.json"


def read_selection(root, data, name):
    path = selection_path(root, data.dataset_name, name)
    record = read_json(path)
    assert record["dataset_version"] == data.dataset_version, f"Retune {name}: data version changed"
    return record


def tune(data, name, root, device, epochs, patience, compact):
    dest = selection_path(root, data.dataset_name, name)
    opts = list(candidates(name, compact))
    protocol = {"dataset_version": data.dataset_version, "seed": CONFIG["tuning_seed"],
                "environment": environment(device), "candidates": opts, "epochs": epochs,
                "patience": patience, "selection": CONFIG["selection"],
                "mode": "compact" if compact else "one-factor", "model": name}
    protocol_id = signature(protocol)
    if dest.exists():
        record = read_json(dest)
        if record["protocol_id"] != protocol_id:
            raise ValueError(f"{dest} already contains a different tuning protocol. Choose --profile.")
        return record
    folder = dest.parent
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    if name == "lp":
        propagation = {}
        for alpha in dict.fromkeys(p["alpha"] for p in opts):
            start = perf_counter()
            propagation[alpha] = propagation_history(data, alpha, max(p["num_iters"] for p in opts), device)
            frame = pd.DataFrame(propagation[alpha])
            frame["elapsed_to_max_s"] = perf_counter() - start
            frame.to_csv(folder / f"alpha_{alpha:g}.csv", index=False)
        for params in opts:
            row = propagation[params["alpha"]][params["num_iters"] - 1]
            results.append({**params, "best_epoch": row["iteration"],
                            "val_accuracy": row["val_accuracy"], "val_macro_f1": row["val_macro_f1"]})
    else:
        inputs = inputs_for(name, data.x, data.edge_index, device)
        for index, params in enumerate(opts):
            path = folder / protocol_id / f"candidate_{index}.json"
            if path.exists():
                results.append(read_json(path))
                continue
            seed_everything(protocol["seed"])
            model = build_model(name, data.num_features, data.num_classes, params).to(device)
            _, history, best = fit(model, inputs, data, {**protocol, "params": params})
            row = {**params, "best_epoch": best["best_epoch"], "epochs_completed": len(history),
                   "val_accuracy": best["validation"]["accuracy"],
                   "val_macro_f1": best["validation"]["macro_f1"],
                   "training_seconds": best["training_seconds"]}
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(path.with_suffix(".csv"), index=False)
            write_json(path, row)
            print(data.dataset_name, name, index, row, flush=True)
            results.append(row)
    frame = pd.DataFrame(results)
    frame.to_csv(folder / "candidates.csv", index=False)
    winner = results[int(frame.val_accuracy.argmax())]
    record = {**protocol, "protocol_id": protocol_id,
              "params": {key: winner[key] for key in opts[0]}, "winner": winner}
    write_json(dest, record)
    print(data.dataset_name, name, "selected", winner, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    parser.add_argument("--model", default="all", choices=(*MODELS, "all"))
    parser.add_argument("--device", default=CONFIG["device"])
    parser.add_argument("--lp-device", default=None)
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--patience", type=int, default=CONFIG["patience"])
    parser.add_argument("--compact", action="store_true")
    profile_argument(parser)
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["cpu_threads"])
    for dataset in names(args.dataset):
        data = load_dataset(dataset)
        for model in MODELS if args.model == "all" else (args.model,):
            device = (args.lp_device or args.device) if model == "lp" else args.device
            tune(data, model, results_root(args), device, args.epochs, args.patience, args.compact)


if __name__ == "__main__":
    main()
