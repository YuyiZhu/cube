"""Reproduce the manual figures from the chain and three-fragment examples."""
import argparse
import csv
import math
from pathlib import Path

from matplotlib import pyplot as plt


TEAL, AMBER, BLUE = "#007462", "#c45713", "#3655a0"


def figure(titles, xlabel):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=14)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color="#e0e7ed")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a9b8bf")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    return fig, axes


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def chain(folder):
    # Fixed analytical parameters for examples/exciton/chain.toml only.
    data = [r for r in rows(folder / "observations.csv") if float(r["time_s"]) <= 4e-9]
    times = [float(r["time_s"]) * 1e9 for r in data]
    fig, (left, right) = figure(("A    Survival probability", "B    Survivor MSD (nm²)"), "Time (ns)")
    for ax, key, scale, curve in (
        (left, "survival", 1, [math.exp(-t) for t in times]),
        (right, "survivor_msd_angstrom2", .01, [2 * 1.5**6 * 2**2 * t for t in times]),
    ):
        ax.plot(times, curve, color=TEAL, lw=2, label="Analytical")
        ax.scatter(times, [float(r[key]) * scale for r in data], s=28, facecolor="white",
                   edgecolor=AMBER, lw=1.5, zorder=3, label="KMC")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
    return fig


def fragments(folder):
    data = rows(folder / "fragment_ensemble.csv")
    diagnostics = rows(folder / "fragment_diagnostics.csv")
    fig, (left, right) = figure(("A    Fragment populations", "B    Participation ratio"), "Time (fs)")
    names = list(dict.fromkeys(r["fragment"] for r in data))
    for i, name in enumerate(names):
        color, symbol = (TEAL, AMBER, BLUE)[i % 3], ("o", "s", "^", "D")[i % 4]
        selected = [r for r in data if r["fragment"] == name]
        errors = [float(r["population_sem"]) for r in selected] if selected[0]["population_sem"] else None
        left.errorbar([float(r["time_fs"]) for r in selected],
                      [float(r["population"]) for r in selected],
                      yerr=errors, color=color,
                      marker=symbol, markersize=4, lw=1.8, label=name)
    left.set_ylim(-.03, 1.05)
    left.legend(frameon=False, ncol=3, loc="upper right")
    errors = ([float(r["mean_participation_ratio_sem"]) for r in diagnostics]
              if diagnostics[0]["mean_participation_ratio_sem"] else None)
    right.errorbar([float(r["time_fs"]) for r in diagnostics],
                   [float(r["mean_participation_ratio"]) for r in diagnostics],
                   yerr=errors,
                   color=BLUE, marker="o", markersize=4, lw=1.8)
    right.set_ylim(.95, len(names)+.05)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=["chain", "fragments"])
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 11, "text.color": "#18324a", "axes.labelcolor": "#354d61",
                         "xtick.color": "#354d61", "ytick.color": "#354d61"})
    plot = chain if args.example == "chain" else fragments
    fig = plot(args.results)
    fig.savefig(args.output, dpi=180, bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__":
    main()
