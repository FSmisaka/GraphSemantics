import argparse

import numpy as np
import pandas as pd
import torch

from config.common import CONFIG, DATASETS
from src.data.dataset import load_dataset, names
from src.io import profile_argument, read_json, results_root, write_json


def label_joint(edge_index, y, num_classes):
    row, col = np.asarray(edge_index)
    mask = row != col
    y = np.asarray(y)
    counts = np.bincount(y[row[mask]] * num_classes + y[col[mask]],
                         minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return counts / counts.sum() if counts.sum() else np.full_like(counts, np.nan, dtype=float)


def edge_homophily(joint):
    return float(np.trace(joint))


def adjusted_homophily(joint):
    prior = float(np.square(joint.sum(axis=1)).sum())
    return (edge_homophily(joint) - prior) / (1 - prior) if np.isfinite(prior) and prior < 1 else None


def label_informativeness(joint):
    a, b = joint.sum(axis=1), joint.sum(axis=0)
    a_positive = a[a > 0]
    entropy = -np.sum(a_positive * np.log(a_positive))
    if not entropy:
        return None
    mask = joint > 0
    mutual = np.sum(joint[mask] * np.log(joint[mask] / np.outer(a, b)[mask]))
    return float(mutual / entropy)


def compatibility_matrix(joint):
    prior = joint.sum(axis=1, keepdims=True)
    return np.divide(joint, prior, out=np.full_like(joint, np.nan), where=prior > 0)


def structure(edge_index, data):
    joint = label_joint(edge_index, data.y, data.num_classes)
    return {"homophily": edge_homophily(joint), "adjusted_homophily": adjusted_homophily(joint),
            "li": label_informativeness(joint)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", choices=(*DATASETS, "all"))
    profile_argument(parser)
    args = parser.parse_args()
    root = results_root(args)
    dest = root / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CONFIG["cpu_threads"])
    originals, modified = [], []
    for name in names(args.dataset):
        data = load_dataset(name)
        for model in ("mlp", "lp", "graphsage"):
            assert (root / "tuning" / name / model / "selected.json").is_file(), (
                "Freeze E1.1 selections before descriptive label statistics")
        degree = np.bincount(data.edge_index[0].numpy(), minlength=data.num_nodes)
        stats = {"dataset": name, **data.stats, "average_degree": float(degree.mean()),
                 "isolates": int((degree == 0).sum()), **structure(data.edge_index, data)}
        write_json(dest / f"dataset_{name}.json", stats)
        originals.append({k: v for k, v in stats.items() if isinstance(v, (int, float, str))})
        pd.DataFrame({"degree": np.arange(degree.max() + 1),
                      "nodes": np.bincount(degree)}).to_csv(dest / f"degrees_{name}.csv", index=False)
        classes = data.label_names if name == "history" else list(range(data.num_classes))
        joint = label_joint(data.edge_index, data.y, data.num_classes)
        pd.DataFrame(compatibility_matrix(joint), index=classes,
                     columns=classes).to_csv(dest / f"compatibility_{name}.csv")
        pd.DataFrame({"label": np.arange(data.num_classes), "name": classes,
                      "nodes": torch.bincount(data.y, minlength=data.num_classes).tolist()}
                     ).to_csv(dest / f"classes_{name}.csv", index=False)
        for path in sorted((root / "graphs" / name / data.dataset_version).glob("*/*/metadata.json")):
            info = read_json(path)
            edges = torch.load(path.with_name("edges.pt"), weights_only=True)
            assert np.array_equal(np.bincount(edges[0], minlength=data.num_nodes), degree)
            modified.append({"dataset": name, **info, **structure(edges, data)})
    pd.DataFrame(originals).to_csv(dest / "graph_statistics.csv", index=False)
    if modified:
        pd.DataFrame(modified).to_csv(dest / "rewire_statistics.csv", index=False)


if __name__ == "__main__":
    main()
