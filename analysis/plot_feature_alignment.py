"""Compare Spotify features with held-out MERT logistic decision scores."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

output = Path(__file__).resolve().parent
tracks = pd.read_csv(output / "logistic_held_out_predictions.csv")
probability = tracks.mert_jack_probability.clip(1e-12, 1 - 1e-12)
tracks["score"] = np.log(probability / (1 - probability))
colors = {"Jack": "#275DA3", "Sinclair": "#B85635"}
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
rows = []
for ax, (feature, label) in zip(
    axes, [("energy", "Spotify energy (0–1)"), ("tempo", "Spotify tempo (BPM)")], strict=True
):
    joined = tracks.dropna(subset=[feature, "score"])
    correlations = {}
    for group, subset in [("All", joined), *joined.groupby("library_label")]:
        rho = float(spearmanr(subset[feature], subset.score).statistic)
        rows.append({"feature": feature, "library": group, "songs": len(subset), "spearman_rho": rho})
        correlations[group] = rho
        if group in colors:
            ax.scatter(subset[feature], subset.score, s=12, alpha=.32, color=colors[group],
                       linewidths=0, label=group, rasterized=True)
    ax.axhline(0, color="#434A55", linestyle="--", linewidth=1)
    ax.set(xlabel=label, title="Spearman ρ  " + "   ·   ".join(
        f"{group} {correlations[group]:+.2f}" for group in ["All", "Jack", "Sinclair"]
    ))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Held-out MERT score (log-odds of Jack)")
axes[0].legend(title="Actual library", loc="lower left", markerscale=1.5, framealpha=.95)
fig.suptitle("Do Spotify energy and tempo line up with MERT’s predictions?", fontweight="bold", fontsize=15)
fig.supxlabel(f"{len(tracks):,} songs · Five artist-held-out folds · Dashed line marks the decision threshold",
              fontsize=10, y=.04)
fig.tight_layout(rect=(0, .08, 1, .93))
fig.savefig(output / "spotify_mert_feature_alignment.png", dpi=200, facecolor="white")
pd.DataFrame(rows).to_csv(output / "spotify_mert_feature_alignment.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
