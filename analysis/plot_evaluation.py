"""Generate a comparison figure from either evaluation CSV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
parser.add_argument("--pilot", action="store_true", help="Mark the chart as an incomplete pilot")
parser.add_argument("--format", choices=["svg", "png"], default="svg")
args = parser.parse_args()
data = pd.read_csv(args.results)
is_baseline = "model" in data
names = {
    "spotify": "Spotify audio features", "mert": "MERT embeddings",
    "layer_3": "Full preview · Layer 3", "layer_6": "Full preview · Layer 6",
    "layer_9": "Full preview · Layer 9", "layer_12": "Full preview · Layer 12",
    "six_windows": "Six 5-second windows · Layer 12",
}
labels = data["model" if is_baseline else "representation"].map(names)
fig, axes = plt.subplots(1, 2, figsize=(11, max(3.1, .75 * len(labels) + 1.8)),
                         sharey=True, layout="constrained")
title = "Library membership from audio" if is_baseline else "MERT layer and pooling sensitivity"
if args.pilot:
    title += " (pilot)"
fig.suptitle(title, fontsize=16, fontweight="bold")
positions = np.arange(len(labels))[::-1]
for ax, metric, title in zip(axes, ["balanced_accuracy", "roc_auc"],
                             ["Balanced accuracy", "ROC-AUC"], strict=True):
    values = data[metric]
    ax.barh(positions, values, height=.55, color="#2463A0")
    ax.axvline(.5, color="#777", linestyle="--", linewidth=1)
    ax.set(xlim=(0, 1.11), yticks=positions, yticklabels=labels, title=title)
    ax.set_xticks(np.arange(0, 1.01, .25))
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    for y, value in zip(positions, values, strict=True):
        ax.text(value + .022, y, f"{value:.1%}" if metric == "balanced_accuracy" else f"{value:.3f}",
                va="center")
fig.supxlabel(f"{data.songs.iloc[0]:,} matched songs · five artist-held-out folds", fontsize=10)
fig.savefig(args.results.with_suffix(f".{args.format}"), dpi=200)
