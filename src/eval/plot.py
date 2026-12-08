import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from config.common import DATASETS
from src.io import profile_argument, results_root

BLUE, RED, GRAY = "#3572C6", "#C94F4F", "#4B5563"
COLORS = (BLUE, RED, GRAY)
NAMES = {"wikics": "WikiCS", "roman_empire": "Roman-empire", "history": "History"}


def setup_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    options = ("Times New Roman", "Songti SC", "SimSun", "STSong")
    plt.rcParams.update({
        "font.family": [f for f in options if f in available] + ["STIXGeneral", "DejaVu Sans"],
        "axes.unicode_minus": False, "mathtext.fontset": "stix", "axes.edgecolor": "#8A8F98",
        "axes.linewidth": 0.8, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
        "figure.facecolor": "white",
    })


def save(fig, folder, name):
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def legend(figure, handles=None, labels=None, cols=3):
    if handles is None:
        handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=cols, loc="lower center", frameon=False,
                  bbox_to_anchor=(0.5, 0.005))
    figure.subplots_adjust(bottom=0.23)


def errbar(ax, x, y, sd, label, color=BLUE, marker="o"):
    ax.plot(x, y, "-", marker=marker, color=color, label=label, markersize=3.2, linewidth=1.2)
    mask = np.isfinite(sd)
    if mask.any():
        ax.errorbar(np.asarray(x)[mask], np.asarray(y)[mask], yerr=np.asarray(sd)[mask],
                    fmt="none", ecolor=color, capsize=2, linewidth=0.9)


def learning(root, folder):
    history = root / "e11" / "history"
    common = {p.parent.name for p in (history / "mlp").glob("seed_*/history.csv")} & {
        p.parent.name for p in (history / "graphsage").glob("seed_*/history.csv")
    }
    seed = "seed_42" if "seed_42" in common else min(common)
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.6))
    for i, (run, label) in enumerate((("mlp", "MLP"), ("graphsage", "GraphSAGE"))):
        frame = pd.read_csv(history / run / seed / "history.csv")
        for split, color in (("train", BLUE), ("val", RED)):
            axes[0, i].plot(frame.epoch, frame[f"{split}_loss"], color=color, label=split)
            axes[1, i].plot(frame.epoch, 100 * frame[f"{split}_accuracy"], color=color, label=split)
        axes[0, i].set_title(label)
        axes[1, i].set_xlabel("Epoch")
        axes[0, i].set_ylabel("Cross entropy")
    lp = pd.read_csv(root / "e11/history/lp/deterministic/history.csv")
    for ax, metric in zip(axes[:, 2], ("macro_f1", "accuracy")):
        for split, color in (("train", BLUE), ("val", RED)):
            ax.plot(lp.iteration, 100 * lp[f"{split}_{metric}"], color=color, label=split)
    axes[0, 2].set_title("LP")
    axes[0, 2].set_ylabel("Macro-F1 (%)")
    axes[1, 2].set_xlabel("Iteration")
    for ax in axes[1]:
        ax.set_ylabel("Accuracy (%)")
    fig.subplots_adjust(wspace=0.54, hspace=0.41, top=0.92, left=0.09, right=0.98)
    legend(fig, cols=2)
    save(fig, folder, "learning_curves_history")


def ablation(summary, folder):
    frame = pd.read_csv(summary / "feature_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    for ax, metric, ylabel in zip(axes, ("accuracy", "macro_f1"), ("Accuracy (%)", "Macro-F1 (%)")):
        for i, (kind, color) in enumerate(zip(("self", "neighbor", "both"), COLORS)):
            data = frame[frame.variant == kind].set_index("dataset").loc[list(DATASETS)]
            d = 100 * data[f"{metric}_std"].to_numpy()
            ax.bar(np.arange(3) + (i - 1) * 0.24, 100 * data[f"{metric}_mean"], width=0.23,
                   yerr=d if np.isfinite(d).any() else None, capsize=2, color=color, label=kind.capitalize())
        ax.set_xticks(np.arange(3), NAMES.values())
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    fig.subplots_adjust(wspace=0.38, left=0.085, right=0.99)
    legend(fig)
    save(fig, folder, "feature_ablation")


def compatibility(summary, folder):
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.25), layout="constrained")
    for ax, (dataset, label) in zip(axes, NAMES.items()):
        a = pd.read_csv(summary / f"compatibility_{dataset}.csv", index_col=0).to_numpy()
        img = ax.imshow(a, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ticks = np.arange(0, a.shape[0], 2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(label)
        ax.set_xlabel("Neighbor class")
    axes[0].set_ylabel("Source class")
    fig.colorbar(img, ax=axes, shrink=0.72, label="Conditional probability")
    save(fig, folder, "label_compatibility")


def rewire(summary, folder):
    data = pd.read_csv(summary / "rewire.csv")
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.5), sharex=True)
    metrics = (("accuracy", "Accuracy (%)", 100), ("macro_f1", "Macro-F1 (%)", 100),
               ("acc_gain", "Accuracy Gain (pp)", 1), ("f1_gain", "Macro-F1 Gain (pp)", 1))
    for ax, (metric, label, scale) in zip(axes.flat, metrics):
        for (dataset, name), color, marker in zip(NAMES.items(), COLORS, ("o", "s", "^")):
            rows = data[data.dataset == dataset].sort_values("strength")
            errbar(ax, rows.strength, scale * rows[f"{metric}_mean"],
                   scale * rows[f"{metric}_std"], name, color, marker)
        ax.set_ylabel(label)
        ax.set_xticks([0, .25, .5, .75, 1])
        if metric.endswith("_gain"):
            ax.axhline(0, color="#A8A8A8", linewidth=0.8)
            ax.set_xlabel("Rewiring strength")
    fig.subplots_adjust(wspace=0.36, hspace=0.30, top=0.96, left=0.09, right=0.98)
    legend(fig)
    save(fig, folder, "rewire")


def semantics(summary, folder):
    frame = pd.read_csv(summary / "semantic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    for ax, metric, label in zip(axes, ("accuracy", "macro_f1"), ("Accuracy (%)", "Macro-F1 (%)")):
        for color, rep in zip(COLORS, ("RoBERTa", "Qwen3-Embedding")):
            rows = frame[frame.representation == rep]
            if rows.empty:
                continue
            rows = rows.set_index("model").loc[["mlp", "graphsage"]]
            errbar(ax, [0, 1], 100 * rows[f"{metric}_mean"], 100 * rows[f"{metric}_std"], rep, color)
        ax.set_xticks([0, 1], ["MLP", "GraphSAGE"])
        ax.set_ylabel(label)
    fig.subplots_adjust(left=0.085, right=0.96, wspace=0.34)
    legend(fig)
    save(fig, folder, "semantic_interaction")


def node_gain(summary, folder):
    frame = pd.read_csv(summary / "confidence_groups.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.35))
    for ax, (dataset, label) in zip(axes, NAMES.items()):
        group = frame[frame.dataset == dataset].groupby("group")
        axis = np.arange(1, 6)
        errbar(ax, axis, 100 * group.gain.mean(), 100 * group.gain.std(),
               "Graph Gain (pp)", RED, "s")
        ax.axhline(0, color="#A8A8A8", linewidth=0.8)
        ax.set_title(label)
        ax.set_xticks(axis)
        ax.set_xlabel("MLP confidence group")
        ax.set_ylabel("Graph Gain (pp)")
        twin = ax.twinx()
        errbar(twin, axis, 100 * group.mlp_accuracy.mean(), 100 * group.mlp_accuracy.std(),
               "MLP Accuracy (%)", BLUE)
        twin.set_ylim(0, 105)
        twin.set_yticks([0, 50, 100])
        twin.tick_params(axis="y", colors=BLUE)
    fig.subplots_adjust(left=0.09, right=0.94, wspace=0.52, top=0.9)
    legend(fig, [plt.Line2D([], [], color=RED, marker="s"), plt.Line2D([], [], color=BLUE, marker="o")],
           ["Graph Gain (pp)", "MLP Accuracy (%)"], 2)
    fig.subplots_adjust(bottom=0.31)
    save(fig, folder, "node_gain")


def feature_noise(summary, folder):
    values = pd.read_csv(summary / "feature_noise.csv")
    gains = pd.read_csv(summary / "feature_noise_gain.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.65))
    for ax, metric in zip(axes, ("accuracy", "macro_f1")):
        for name, label, color in (("mlp", "MLP", GRAY), ("graphsage", "GraphSAGE", BLUE)):
            rows = values[values.model == name].sort_values("strength")
            errbar(ax, rows.strength, 100 * rows[f"{metric}_mean"], 100 * rows[f"{metric}_std"],
                   label, color)
        ax.set_ylabel("Accuracy (%)" if metric == "accuracy" else "Macro-F1 (%)")
    for prefix, label, color in (("acc", "Accuracy", BLUE), ("f1", "Macro-F1", RED)):
        rows = gains.sort_values("strength")
        errbar(axes[2], rows.strength, rows[f"{prefix}_gain_mean"], rows[f"{prefix}_gain_std"],
               label, color, marker="s")
    axes[2].set_ylabel("Graph Gain (pp)")
    for ax in axes:
        ax.set_xlabel("Noise strength")
    fig.subplots_adjust(left=0.085, right=0.98, wspace=0.43)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    legend(fig, h1 + h2, l1 + [label + " gain" for label in l2], cols=4)
    fig.subplots_adjust(bottom=0.3)
    save(fig, folder, "feature_noise")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    profile_argument(parser)
    args = parser.parse_args()
    root = results_root(args)
    summary = root / "summary"
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    setup_style()
    learning(root, folder)
    for file, plot in (("feature_ablation.csv", ablation), ("graph_statistics.csv", compatibility),
                       ("rewire.csv", rewire), ("semantic.csv", semantics),
                       ("confidence_groups.csv", node_gain), ("feature_noise.csv", feature_noise)):
        if (summary / file).exists():
            plot(summary, folder)
        elif not args.partial and file != "feature_noise.csv":
            raise FileNotFoundError(summary / file)


if __name__ == "__main__":
    main()
