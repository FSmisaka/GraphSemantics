import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config.common import CONFIG, DATASETS
from config.experiments import CONFIG as EXP
from src.data.dataset import load_dataset, names
from src.io import profile_argument, results_root, write_json


def confidence_groups(predictions, n_groups=EXP["node"]["groups"]):
    ordered = predictions.sort_values(["confidence", "node_id"]).copy()
    splits = np.array_split(np.arange(len(ordered)), n_groups)
    ordered["group"] = np.repeat(np.arange(1, n_groups + 1), [len(s) for s in splits])
    return ordered[["node_id", "group"]]


def paired_errors(mlp_preds, sage_preds):
    joined = mlp_preds.merge(sage_preds, on="node_id", validate="one_to_one", suffixes=("_mlp", "_sage"))
    assert len(joined) == len(mlp_preds) == len(sage_preds)
    assert (joined.y_true_mlp == joined.y_true_sage).all()
    m, s = joined.y_pred_mlp == joined.y_true_mlp, joined.y_pred_sage == joined.y_true_mlp
    joined["mlp_ok"], joined["sage_ok"] = m, s
    joined["outcome"] = np.select([m & s, ~m & s, m & ~s],
                                  ["both_correct", "helped", "hurt"], "both_wrong")
    return joined


def error_summary(paired):
    counts = {k: int((paired.outcome == k).sum())
              for k in ("both_correct", "helped", "hurt", "both_wrong")}
    n = len(paired)
    gain = (counts["helped"] - counts["hurt"]) / n
    assert np.isclose(gain, paired.sage_ok.mean() - paired.mlp_ok.mean())
    return {"n": n, **counts, **{f"{k}_rate": v / n for k, v in counts.items()},
            "mlp_accuracy": paired.mlp_ok.mean(), "sage_accuracy": paired.sage_ok.mean(),
            "gain": gain}


def classwise_metrics(data, predictions):
    labels = np.arange(data.num_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions.y_true, predictions.y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"label": labels, "class": data.label_names,
                         "train": np.bincount(data.y[data.train_mask], minlength=len(labels)),
                         "test": support, "precision": precision, "recall": recall, "f1": f1})


def select_cases(data, paired, seed=EXP["node"]["seed"], llm_predictions=None):
    spec = EXP["node"]
    rng = np.random.default_rng(seed)
    row, col = data.edge_index.numpy()
    classes = data.label_names
    output = []
    for kind in ("helped", "hurt"):
        ids = paired.index[paired.outcome == kind].to_numpy()
        chosen = rng.choice(ids, min(len(ids), spec["cases_per_type"]), replace=False)
        for index in chosen:
            sample = paired.loc[index]
            node = int(sample.node_id)
            neighbors = col[row == node]
            counts = np.bincount(data.y.numpy()[neighbors], minlength=data.num_classes)
            examples = rng.choice(neighbors, min(len(neighbors), spec["neighbor_titles"]), replace=False)
            record = {
                "outcome": kind, "node_id": node, "title": data.title[node],
                "description": data.description[node][:spec["description_chars"]],
                "true": classes[sample.y_true_mlp], "mlp": classes[sample.y_pred_mlp],
                "graphsage": classes[sample.y_pred_sage],
                "mlp_confidence": sample.confidence_mlp, "graphsage_confidence": sample.confidence_sage,
                "neighbor_classes": {label: int(n) for label, n in zip(classes, counts) if n},
                "neighbors": [{"node_id": int(n), "title": data.title[n]} for n in examples],
            }
            if llm_predictions is not None and node in llm_predictions.index:
                pred = int(llm_predictions.loc[node, "y_pred"])
                record["llm"] = classes[pred] if pred >= 0 else "invalid"
            output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["seeds"])
    profile_argument(parser)
    args = parser.parse_args()
    root = results_root(args)
    dest = root / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    pairs, groups, classwise = [], [], []
    llm_path = root / "e31/history/test/predictions.csv"
    llm = pd.read_csv(llm_path).set_index("node_id") if llm_path.exists() else None
    for name in names(args.dataset):
        data = load_dataset(name)
        for seed in args.seeds:
            predictions = [pd.read_csv(root / "e11" / name / model / f"seed_{seed}" / "predictions.csv")
                           for model in ("mlp", "graphsage")]
            expected = data.node_id[data.test_mask].numpy()
            assert all(np.array_equal(frame.node_id, expected) and np.array_equal(
                frame.y_true, data.y.numpy()[expected]) for frame in predictions)
            paired = paired_errors(*predictions)
            groups_here = confidence_groups(predictions[0])
            by_group = paired.merge(groups_here, on="node_id", validate="one_to_one").groupby("group")
            pairs.append({"dataset": name, "seed": seed, **error_summary(paired)})
            for group, samples in by_group:
                groups.append({"dataset": name, "seed": seed, "group": group, **error_summary(samples),
                               "mean_confidence": samples.confidence_mlp.mean()})
            if name == "history":
                for model, frame in zip(("mlp", "graphsage"), predictions):
                    classwise.append(classwise_metrics(data, frame).assign(seed=seed, model=model))
                if seed == EXP["node"]["seed"]:
                    write_json(dest / "history_cases.json", select_cases(data, paired, seed, llm))
    pd.DataFrame(pairs).to_csv(dest / "paired_errors.csv", index=False)
    pd.DataFrame(groups).to_csv(dest / "confidence_groups.csv", index=False)
    if classwise:
        pd.concat(classwise).to_csv(dest / "history_classwise.csv", index=False)


if __name__ == "__main__":
    main()
