"""Figure of the README: force error against the channel cost removed.

    python -m experiments.plot_pruning
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
METHODS = {
    "bmuon_mu": ("BMuon, ranked by μ", "#257de0", "o"),
    "bmuon_mag": ("BMuon, ranked by magnitude", "#00b894", "s"),
    "muon_mag": ("Muon, ranked by magnitude", "#f47230", "^"),
}
PANELS = [
    ("Pruned after training", {
        "bmuon_mu": ("classic-bmuon-wd1e3", "alloc"),
        "bmuon_mag": ("classic-bmuon-wd1e3", "magnitude"),
        "muon_mag": ("classic-nequix-mp-1", "magnitude"),
    }),
    ("Pruned gradually during training", {
        "bmuon_mu": ("mp1-gradual-bmuon-mu-wd1e3", None),
        "bmuon_mag": ("mp1-gradual-bmuon-mag-wd1e3", None),
        "muon_mag": ("mp1-gradual-muon-mag-wd1e3", None),
    }),
]


def load(path):
    curves = defaultdict(list)
    for row in csv.DictReader(open(path)):
        point = (100 * float(row["cost_removed"]), float(row["force_mae"]))
        curves[row["name"], row["method"]].append(point)
        curves[row["name"], None].append(point)
    return {key: sorted(points) for key, points in curves.items()}


def main():
    curves = load(ROOT / "results" / "gradual_pruning.csv")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), facecolor="white")
    for ax, (title, series) in zip(axes, PANELS, strict=True):
        for method, key in series.items():
            label, color, marker = METHODS[method]
            x, y = zip(*curves[key], strict=True)
            ax.plot(x, y, color=color, marker=marker, lw=2, ms=7, mec="white", mew=1.2, label=label)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_xlabel("Channel cost removed (%)")
        ax.set_xlim(-3, 95)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Force MAE (meV/Å), 1,000 held-out structures")
    axes[1].set_ylim(0, 70)
    axes[1].text(95, 2, "vertical scale differs from the left panel", ha="right", fontsize=8.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ROOT / "results" / "gradual_pruning.png", dpi=180)


if __name__ == "__main__":
    main()
