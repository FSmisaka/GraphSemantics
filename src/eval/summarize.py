import argparse
from itertools import product

import numpy as np
import pandas as pd

from config.common import CONFIG, DATASETS
from config.experiments import CONFIG as EXP
from src.io import profile_argument, read_json, results_root, signature, write_json

METRICS = ["accuracy", "macro_f1"]
TIMINGS = ["training_seconds", "inference_seconds"]


def aggregate_runs(frame, dimensions):
    columns = [key for key in [*METRICS, *TIMINGS, "acc_gain", "f1_gain", "acc_gg", "f1_gg",
                                "acc_interaction", "f1_interaction"] if key in frame]
    grouped = frame.groupby(dimensions, sort=False, dropna=False)
    means = grouped[columns].mean().add_suffix("_mean")
    deviations = grouped[columns].std(ddof=1).add_suffix("_std")
    result = means.join(deviations).join(grouped.size().rename("runs"))
    if "deterministic" in frame:
        result["deterministic"] = grouped["deterministic"].all()
    return result.reset_index()


def paired(left, right, on):
    joined = left.merge(right, on=on, suffixes=("_left", "_right"), validate="one_to_one")
    assert len(joined) == len(left) or len(joined) == len(right)
    for col in ("test_n", "node_set"):
        if f"{col}_left" in joined:
            assert (joined[f"{col}_left"] == joined[f"{col}_right"]).all(), col
    return joined


def graph_gain(graph, baseline, on=("dataset", "seed")):
    runs = paired(graph, baseline, list(on))
    base = runs[list(on)].copy()
    for short, key in zip(("acc", "f1"), METRICS):
        base[f"{short}_gain"] = 100 * (runs[f"{key}_left"] - runs[f"{key}_right"])
    return base


def interaction_effect(qwen_gain, roberta_gain):
    on = ["dataset", "seed"]
    joined = paired(qwen_gain, roberta_gain, on)
    out = joined[on].copy()
    for key in ("acc", "f1"):
        out[f"{key}_interaction"] = joined[f"{key}_gain_left"] - joined[f"{key}_gain_right"]
    return out


def read_runs(root, exp):
    records = []
    for path in sorted((root / exp).glob("*/*/*/metrics.json")):
        config = read_json(path.with_name("config.json"))
        result = read_json(path)
        assert result["config_id"] == signature(config) and not config["smoke"]
        predictions = pd.read_csv(path.with_name("predictions.csv"), usecols=["node_id", "y_true"])
        ids = predictions.sort_values("node_id")
        assert len(ids) == result["test"]["n"] and ids.node_id.is_unique
        records.append({
            "experiment": exp, **{key: config[key] for key in
                                 ("dataset", "variant", "model", "seed", "deterministic", "features")},
            **{key: result["test"][key] for key in METRICS},
            **{key: result[key] for key in TIMINGS}, "test_n": result["test"]["n"],
            "node_set": signature(ids.values.tolist()),
            "fallback_rate": result["test"].get("fallback_rate"),
            "strength": config.get("perturbation", {}).get("strength"),
            "path": str(path.relative_to(root)),
        })
    return pd.DataFrame(records)


def save(dest, name, frame):
    frame.to_csv(dest / f"{name}.csv", index=False, na_rep="NA")


def assert_coverage(frame, expected, label, partial):
    actual = set(zip(frame.dataset, frame.variant, frame.seed.fillna(-1).astype(int))) if len(frame) else set()
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if (missing or extra) and not partial:
        raise ValueError(f"{label}: missing {missing}; unexpected {extra}")
    return {"expected": len(expected), "observed": len(actual), "missing": missing, "unexpected": extra}


def evaluate_table(root, dest, seeds, partial):
    frames = {exp: read_runs(root, exp) for exp in ("e11", "e12", "e22", "e32", "e33")}
    if frames["e11"].empty:
        raise FileNotFoundError("No tested E1.1 runs")
    base = frames["e11"]
    expected = {
        "e11": set(product(DATASETS, ("mlp", "graphsage"), seeds)) |
               {(d, "lp", -1) for d in DATASETS},
        "e12": set(product(DATASETS, EXP["ablation"], seeds)),
        "e22": set(product(DATASETS, [f"graphsage-r{r:g}" for r in EXP["rewire"]["strengths"] if r], seeds)),
        "e32": set(product(("history",), ("mlp-qwen", "graphsage-qwen"), seeds)),
        "e33": set(product(EXP["noise"]["datasets"],
                           [f"{m}-noise{r:g}" for m, r in product(("mlp", "graphsage"),
                                                                 EXP["noise"]["strengths"])], seeds)),
    }
    audit = {exp: assert_coverage(frame[~frame.variant.str.endswith("-normalized")] if len(frame) else frame,
                                  expected[exp], exp, partial or (exp == "e33" and frame.empty))
             for exp, frame in frames.items()}
    semantic_frame = frames["e32"]
    if len(semantic_frame) and semantic_frame.variant.str.endswith("-normalized").any():
        normalized = semantic_frame[semantic_frame.variant.str.endswith("-normalized")]
        expected_normalized = set(product(("history",), ("mlp-roberta-normalized", "graphsage-roberta-normalized"),
                                          seeds))
        audit["e32_normalized"] = assert_coverage(normalized, expected_normalized, "e32_normalized", partial)
    mlp = base[base.model == "mlp"]
    sage = base[base.model == "graphsage"]
    gain = graph_gain(sage, mlp)
    save(dest, "e11_runs", base)
    save(dest, "main", aggregate_runs(base, ["dataset", "model"]))
    save(dest, "graph_gain_runs", gain)
    save(dest, "graph_gain", aggregate_runs(gain, ["dataset"]))
    used = [base]
    for exp, frame in frames.items():
        if exp == "e11" or frame.empty:
            continue
        used.append(frame)
        save(dest, f"{exp}_runs", frame)
        if exp == "e12":
            save(dest, "feature_ablation", aggregate_runs(frame, ["dataset", "variant"]))
            both = frame[frame.variant == "both"]
            diffs = []
            for control in ("self", "neighbor"):
                diff = graph_gain(both, frame[frame.variant == control]).assign(control=control)
                diffs.append(diff)
            paired_ablation = pd.concat(diffs, ignore_index=True)
            save(dest, "feature_ablation_gains_runs", paired_ablation)
            save(dest, "feature_ablation_gains", aggregate_runs(paired_ablation, ["dataset", "control"]))
        if exp == "e22":
            augmented = pd.concat([sage.assign(strength=0), frame], ignore_index=True)
            baseline = mlp.drop(columns="strength").merge(
                augmented[["dataset", "seed", "strength"]], on=["dataset", "seed"])
            rewired_gain = graph_gain(augmented, baseline, ("dataset", "seed", "strength"))
            detail = augmented.merge(rewired_gain, on=["dataset", "seed", "strength"])
            save(dest, "rewire_paired", detail)
            save(dest, "rewire", aggregate_runs(detail, ["dataset", "strength"]))
        if exp == "e32":
            ref = base[(base.dataset == "history") & (base.model != "lp")]
            semantic = pd.concat([ref.assign(representation="RoBERTa"),
                                  frame.assign(representation=np.where(frame.variant.str.endswith("-normalized"),
                                                                       "RoBERTa L2", "Qwen3-Embedding"))],
                                 ignore_index=True)
            in_graph, no_graph = semantic[semantic.model == "graphsage"], semantic[semantic.model == "mlp"]
            changes = graph_gain(in_graph, no_graph, ("dataset", "seed", "representation"))
            qwen = changes[changes.representation == "Qwen3-Embedding"]
            comparisons = []
            for rep in ("RoBERTa", "RoBERTa L2"):
                ref_gain = changes[changes.representation == rep]
                if len(ref_gain):
                    comparisons.append(interaction_effect(qwen, ref_gain).assign(reference=rep))
            interactions = pd.concat(comparisons, ignore_index=True)
            save(dest, "semantic", aggregate_runs(semantic, ["representation", "model"]))
            save(dest, "semantic_gain", aggregate_runs(changes, ["representation"]))
            save(dest, "semantic_interaction_runs", interactions)
            save(dest, "semantic_interaction", aggregate_runs(interactions, ["reference"]))
        if exp == "e33":
            gains = graph_gain(frame[frame.model == "graphsage"], frame[frame.model == "mlp"],
                               ("dataset", "seed", "strength"))
            save(dest, "feature_noise", aggregate_runs(frame, ["dataset", "strength", "model"]))
            save(dest, "feature_noise_gain", aggregate_runs(gains, ["dataset", "strength"]))
    llm_path = root / "e31/history/test/metrics.json"
    matched = []
    if llm_path.exists():
        llm = read_json(llm_path)
        ids = read_json(root / "e31/test_node_ids.json")
        llm_preds = pd.read_csv(llm_path.with_name("predictions.csv"))
        assert llm["n"] == len(ids) and llm_preds.node_id.tolist() == ids
        if llm["scope"] == "subset":
            assert len(ids) >= 1000
        for row in pd.concat(used).itertuples():
            if row.dataset != "history" or row.experiment not in ("e11", "e32"):
                continue
            folder = root / row.path.replace("/metrics.json", "")
            if llm["scope"] == "subset":
                metric = folder / "metrics-matched.json"
                prediction = folder / "predictions-matched.csv"
            else:
                metric = folder / "metrics.json"
                prediction = folder / "predictions.csv"
            if partial and not metric.exists():
                continue
            actual = pd.read_csv(prediction)
            assert np.array_equal(actual.node_id, ids) and np.array_equal(actual.y_true, llm_preds.y_true)
            matched.append({"variant": row.variant, "deterministic": row.deterministic,
                            **{m: read_json(metric)["test"][m] for m in METRICS}})
        matched.append({"variant": "Qwen3 classifier", "deterministic": True,
                        **{m: llm[m] for m in METRICS}})
        save(dest, "llm_comparison", aggregate_runs(pd.DataFrame(matched), ["variant"]))
        save(dest, "llm_test", pd.DataFrame([llm]))
    elif not partial:
        raise FileNotFoundError(f"No E3.1 test metrics at {llm_path}")
    audit["e31"] = {"tested": llm_path.exists()}
    write_json(dest / "coverage.json", audit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="Allow missing experiments and record them")
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["seeds"])
    profile_argument(parser)
    args = parser.parse_args()
    root = results_root(args)
    dest = root / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    evaluate_table(root, dest, args.seeds, args.partial)


if __name__ == "__main__":
    main()
