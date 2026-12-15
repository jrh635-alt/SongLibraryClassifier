#!/usr/bin/env python3
"""Render the report's taller UMAP figures from the canonical explorer data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
REPORT_FIGURES = ROOT / "report" / "figures"
DATA_PATH = ROOT / "docs" / "data.json"
PURPLE = "#57068c"
TEAL = "#00766f"
BORDER = "#ddd5e6"


def load_data():
    data = json.loads(DATA_PATH.read_text())
    tracks = data["tracks"]
    coordinates = np.array([(track["x"], track["y"]) for track in tracks])
    libraries = np.array([track["library"] for track in tracks])
    return data, tracks, coordinates, libraries


def style_map_axis(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.9)


def shortened_title(title, limit=23):
    return title if len(title) <= limit else f"{title[:limit - 1].rstrip()}…"


def scatter_membership(axis, coords, libraries, alpha=0.72, size=7):
    jack = libraries == 0
    sinclair = libraries == 1
    axis.scatter(coords[jack, 0], coords[jack, 1], s=size, c=PURPLE, alpha=alpha,
                 edgecolors="none", rasterized=False)
    axis.scatter(coords[sinclair, 0], coords[sinclair, 1], s=size * 1.08, c=TEAL,
                 alpha=alpha, marker="^", edgecolors="none", rasterized=False)


def build_membership_figure(data, tracks, coords, libraries):
    # Original figure: 9.197 x 5.147 in. This remake keeps the width and grows
    # the canvas to 6.434 in, making each plotting region genuinely taller.
    figure = plt.figure(figsize=(9.1967, 6.4333), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=(1.22, 1), hspace=0.08, wspace=0.03)

    top = figure.add_subplot(grid[0, :])
    scatter_membership(top, coords, libraries, size=7)
    style_map_axis(top)
    top.set_title("Library membership", fontsize=14, fontweight="bold", pad=7)
    top.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", label="Jack", markerfacecolor=PURPLE,
                   markersize=8),
            Line2D([0], [0], marker="^", color="w", label="Sinclair", markerfacecolor=TEAL,
                   markersize=8),
        ],
        loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc",
        fontsize=10,
    )

    for axis, case in zip((figure.add_subplot(grid[1, i]) for i in range(3)),
                          data["canonical_cases"]):
        scatter_membership(axis, coords, libraries, alpha=0.17, size=6)
        selected = case["index"]
        neighbors = [index for index, _ in case["neighbors"]]
        neighbor_colors = np.where(libraries[neighbors] == 0, PURPLE, TEAL)
        axis.scatter(coords[neighbors, 0], coords[neighbors, 1], s=30, marker="D",
                     c=neighbor_colors, edgecolors="white", linewidths=0.5, zorder=3)
        axis.scatter(coords[selected, 0], coords[selected, 1], s=54, marker="o",
                     facecolors="white", edgecolors="#1d1d1d", linewidths=1.5, zorder=4)
        style_map_axis(axis)
        track = tracks[selected]
        axis.set_title(shortened_title(track["title"]), fontsize=11, fontweight="bold", pad=6)
        axis.set_xlabel(f"Actual {track['library'] and 'Sinclair' or 'Jack'}  ·  "
                        f"Predicted {case['predicted']}", fontsize=8, labelpad=4)

    figure.savefig(REPORT_FIGURES / "umap-membership-and-error-remade.pdf", bbox_inches="tight")
    plt.close(figure)


def build_overlay_figure(tracks, coords):
    # Original figure: 9.926 x 4.997 in. This remake keeps the width and grows
    # the canvas to 6.246 in while recalculating every scatter panel.
    features = [
        "acousticness", "danceability", "energy", "loudness", "valence", "tempo",
        "speechiness", "instrumentalness", "liveness",
    ]
    labels = {
        "acousticness": "Acousticness", "danceability": "Danceability", "energy": "Energy",
        "loudness": "Loudness", "valence": "Valence", "tempo": "Tempo",
        "speechiness": "Speechiness", "instrumentalness": "Instrumentalness", "liveness": "Liveness",
    }
    ranges = {feature: (0, 1) for feature in features}
    ranges["loudness"] = (-40, 2)
    ranges["tempo"] = (45, 225)

    figure = plt.figure(figsize=(9.926, 6.246), constrained_layout=True)
    grid = figure.add_gridspec(3, 4, hspace=0.24, wspace=0.08)
    cmap = plt.get_cmap("viridis")

    for index, feature in enumerate(features):
        axis = figure.add_subplot(grid[index // 4, index % 4])
        values = np.array([track["features"].get(feature, np.nan) for track in tracks], dtype=float)
        lower, upper = ranges[feature]
        scatter = axis.scatter(coords[:, 0], coords[:, 1], c=values, s=6, cmap=cmap,
                               norm=Normalize(lower, upper), edgecolors="none", alpha=0.88)
        style_map_axis(axis)
        axis.set_title(labels[feature], fontsize=11, fontweight="bold", pad=5)
        color_axis = axis.inset_axes([0.02, -0.22, 0.96, 0.10])
        colorbar = figure.colorbar(scatter, cax=color_axis, orientation="horizontal")
        colorbar.set_ticks((lower, upper))
        colorbar.ax.tick_params(labelsize=7, length=0, pad=2)
        colorbar.outline.set_visible(False)

    note_axis = figure.add_subplot(grid[2, 1])
    note_axis.axis("off")
    note_axis.text(0, 0.63, "Same 1,837 recordings\nin every panel.\n\nScales are specific\nto each feature.",
                   fontsize=10, va="top", color="#333333")
    for empty_index in (2, 3):
        figure.add_subplot(grid[2, empty_index]).axis("off")

    figure.savefig(REPORT_FIGURES / "umap-spotify-wide-remade.pdf", bbox_inches="tight")
    plt.close(figure)


def main():
    data, tracks, coords, libraries = load_data()
    build_membership_figure(data, tracks, coords, libraries)
    build_overlay_figure(tracks, coords)


if __name__ == "__main__":
    main()
