import argparse

import pandas as pd

from config.common import DATASETS
from src.io import profile_argument, read_json, results_root

MODELS = {"mlp": "MLP", "lp": "LP", "graphsage": "GraphSAGE"}
DATA = {"wikics": "WikiCS", "roman_empire": "Roman-empire", "history": "History"}
SHORT = {
    "Historical Study & Educational Resources": r"Historical Study \& Educational Resources",
    "Australia & Oceania": r"Australia \& Oceania",
    "Arctic & Antarctica": r"Arctic \& Antarctica",
}


def percent(value):
    return f"{100 * value:.2f}"


def mean_sd(row, metric, scale=100, sign=""):
    mean = row[f"{metric}_mean"]
    std = row[f"{metric}_std"]
    value = f"{scale * mean:{sign}.2f}"
    return f"${value}\\pm {scale * std:.2f}$" if pd.notna(std) else f"${value}$"


def rows(dest, file, lines):
    (dest / f"{file}.tex").write_text("\n".join(" & ".join(map(str, row)) + r" \\" for row in lines)
                                      + "\n", encoding="utf-8")


def basic(root, source, dest):
    frame = pd.read_csv(source / "main.csv").set_index(["dataset", "model"])
    runs = pd.read_csv(source / "e11_runs.csv")
    summary = []
    for name in DATASETS:
        for model, label in MODELS.items():
            r = frame.loc[name, model]
            summary.append((DATA[name] if model == "mlp" else "", label,
                            mean_sd(r, "accuracy"), mean_sd(r, "macro_f1"),
                            mean_sd(r, "training_seconds", 1), f'{1000 * r.inference_seconds_mean:.1f}'))
    rows(dest, "main", summary)
    gaps = pd.read_csv(source / "graph_gain.csv").set_index("dataset")
    rows(dest, "main_gain", [(DATA[k], mean_sd(gaps.loc[k], "acc_gain", 1, "+"),
                             mean_sd(gaps.loc[k], "f1_gain", 1, "+")) for k in DATASETS])
    tuning, stats = [], []
    env = None
    for k in DATASETS:
        values = read_json(source / f"dataset_{k}.json")
        stats.append((DATA[k], f'{values["nodes"]:,}', f'{values["course_edges"]:,}',
                      values["input_dimensions"], values["classes"],
                      " / ".join(f"{n:,}" for n in values["split_sizes"].values())))
        for model, label in MODELS.items():
            cfg = read_json(root / "tuning" / k / model / "selected.json")
            p = cfg["params"]
            if model == "lp":
                hp = f'{p["alpha"]:g} / {p["num_iters"]}'
                baseline = runs[(runs.dataset == k) & (runs.model == model)].iloc[0]
                tail = percent(baseline.fallback_rate)
            else:
                env = cfg["environment"]
                hp = f'{p["num_layers"]} / {p["lr"]:g} / {p["weight_decay"]:g}'
                tail = "--"
            tuning.append((DATA[k] if model == "mlp" else "", label, hp,
                           percent(cfg["winner"]["val_accuracy"]), tail))
    rows(dest, "tuning", tuning)
    rows(dest, "datasets", stats)
    h = read_json(source / "dataset_history.json")
    c = h["split_class_counts"]
    classwise = pd.read_csv(source / "history_classwise.csv").groupby(["label", "model"]).f1.mean()
    rows(dest, "history_classes", [
        (i, SHORT.get(name, name), f'{c["train"][i]:,}', f'{c["val"][i]:,}', f'{c["test"][i]:,}',
         percent(classwise.loc[i, "mlp"]), percent(classwise.loc[i, "graphsage"]))
        for i, name in enumerate(h["label_names"])
    ])
    packages = env["packages"]
    versions = {"PythonVersion": env["python"], "TorchVersion": packages["torch"],
                "PygVersion": packages["torch-geometric"], "SklearnVersion": packages["scikit-learn"],
                "TransformersVersion": packages["transformers"]}
    return versions


def diagnostics(source, dest):
    table = pd.read_csv(source / "graph_statistics.csv").set_index("dataset")
    rows(dest, "graph_stats", [
        (DATA[name], f"{r.average_degree:.2f}", int(r.isolates), f"{r.homophily:.3f}",
         f"{r.adjusted_homophily:.3f}", f"{r.li:.3f}") for name in DATASETS
        for r in (table.loc[name],)
    ])
    pairs = pd.read_csv(source / "paired_errors.csv")
    columns = ["both_correct", "helped", "hurt", "both_wrong"]
    counts = pairs.groupby("dataset").agg({k: "mean" for k in [*columns, "n", "gain"]})
    rows(dest, "paired", [
        (DATA[name], f"{r.n:.0f}", *(f"{r[k]:.1f} ({100 * r[k] / r.n:.1f})" for k in columns),
         f"{100 * r.gain:+.2f}") for name in DATASETS for r in (counts.loc[name],)
    ])
    for label, file, groups, metric_prefixes in (
        ("ablation", "feature_ablation.csv", ("dataset", "variant"), ("accuracy", "macro_f1")),
        ("ablation_gain", "feature_ablation_gains.csv", ("dataset", "control"), ("acc_gain", "f1_gain")),
    ):
        path = source / file
        if path.exists():
            data = pd.read_csv(path)
            data = data.set_index(list(groups))
            variants = ("self", "neighbor", "both") if label == "ablation" else ("self", "neighbor")
            scale = 100 if label == "ablation" else 1
            rows(dest, label, [(DATA[k] if variant == variants[0] else "", variant.capitalize(),
                                *(mean_sd(data.loc[k, variant], metric, scale) for metric in metric_prefixes))
                               for k in DATASETS for variant in variants])


def language(root, source, dest):
    val = root / "e31/validation.csv"
    if val.exists():
        data = pd.read_csv(val)
        rows(dest, "llm_validation", [
            (r.strategy, r.n, percent(r.accuracy), percent(r.macro_f1),
             percent(r.invalid_rate), f"{r.mean_input_tokens:.0f}", f"{r.inference_seconds:.1f}")
            for r in data.itertuples()
        ])
    compare = source / "llm_comparison.csv"
    if compare.exists():
        data = pd.read_csv(compare)
        order = ["mlp", "lp", "graphsage", "mlp-qwen", "graphsage-qwen",
                 "mlp-roberta-normalized", "graphsage-roberta-normalized", "Qwen3 classifier"]
        names = {"mlp-qwen": "MLP + Qwen3-Embedding", "graphsage-qwen": "GraphSAGE + Qwen3-Embedding",
                 "mlp-roberta-normalized": "MLP + RoBERTa L2",
                 "graphsage-roberta-normalized": "GraphSAGE + RoBERTa L2",
                 "Qwen3 classifier": "Qwen3 冻结分类", **MODELS}
        data = data.set_index("variant")
        rows(dest, "llm_test", [(names[k], mean_sd(data.loc[k], "accuracy"),
                                 mean_sd(data.loc[k], "macro_f1")) for k in order if k in data.index])
    semantic = source / "semantic.csv"
    if semantic.exists():
        data = pd.read_csv(semantic).set_index(["representation", "model"])
        gains = pd.read_csv(source / "semantic_gain.csv").set_index("representation")
        rows(dest, "semantic", [
            (metric if name == "RoBERTa" else "", name,
             mean_sd(data.loc[name, "mlp"], m), mean_sd(data.loc[name, "graphsage"], m),
             mean_sd(gains.loc[name], gain, 1, "+"))
            for m, gain, metric in (("accuracy", "acc_gain", "Accuracy"), ("macro_f1", "f1_gain", "Macro-F1"))
            for name in ("RoBERTa", "Qwen3-Embedding", "RoBERTa L2") if name in gains.index
        ])


def main():
    parser = argparse.ArgumentParser()
    profile_argument(parser)
    args = parser.parse_args()
    root = results_root(args)
    summary = root / "summary"
    dest = summary / "latex"
    dest.mkdir(parents=True, exist_ok=True)
    versions = basic(root, summary, dest)
    (dest / "versions.tex").write_text("".join(
        f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in versions.items()), encoding="utf-8")
    diagnostics(summary, dest)
    language(root, summary, dest)


if __name__ == "__main__":
    main()
