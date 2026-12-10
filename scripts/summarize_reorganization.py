#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy>=1.24"]
# ///
"""Summarize the four-point CSV for one carrier and one MD frame."""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TERMS = ("charged_relaxation", "neutral_relaxation", "total")


def read_frame(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"mol", *TERMS}.issubset(reader.fieldnames or []):
            raise ValueError("expected mol, charged_relaxation, neutral_relaxation and total")
        rows = list(reader)
    ids = [r["mol"].strip() for r in rows]
    if not rows or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("provide one nonempty frame with one row per molecule")
    values = np.array([[float(r[k]) for k in TERMS] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError("relaxation energies must be finite")
    if not np.allclose(values[:, 0] + values[:, 1], values[:, 2], rtol=0, atol=2e-6):
        raise ValueError("total disagrees with the sum of its two components (eV)")
    return ids, values


def write_summary(path, ids, values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("term", "n", "mean_eV", "sample_sd_eV", "min_eV", "min_mol",
                         "p05_eV", "p25_eV", "median_eV", "p75_eV", "p95_eV", "max_eV", "max_mol"))
        for term, x in zip(TERMS, values.T):
            low, high = x.min(), x.max()
            low_ids = "|".join(m for m, v in zip(ids, x) if v == low)
            high_ids = "|".join(m for m, v in zip(ids, x) if v == high)
            sd = x.std(ddof=1) if len(x) > 1 else ""
            writer.writerow((term, len(x), x.mean(), sd, low, low_ids,
                             *np.percentile(x, (5, 25, 50, 75, 95)), high, high_ids))


def plot(path, title, ids, total):
    fig, (sites, hist) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.6, 1]})
    fig.suptitle(title, fontsize=14)
    order = list(range(len(ids)))
    if all(m.isdecimal() for m in ids):
        order.sort(key=lambda i: int(ids[i]))
    sites.scatter(range(len(ids)), total[order], s=18, color="#267b86", zorder=3)
    ticks = np.unique(np.linspace(0, len(ids) - 1, min(6, len(ids)), dtype=int))
    sites.set_xticks(ticks, [ids[order[i]] for i in ticks])
    sites.axhline(total.mean(), color="#ae542f", linestyle="--", label=f"Mean {total.mean():.4f} eV")
    sites.set(xlabel="Molecule ID", ylabel="Reorganization energy (eV)")
    sites.legend(frameon=False)
    hist.hist(total, bins="auto", color="#5b9da5", edgecolor="white")
    hist.set(xlabel="Reorganization energy (eV)", ylabel="Molecule count")
    for ax in (sites, hist):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="one electron.csv or hole.csv")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--title", default="Four-point reorganization energy")
    args = parser.parse_args()
    ids, values = read_frame(args.csv)
    summary = args.output_dir / "summary.csv"
    if summary.resolve() == args.csv.resolve():
        parser.error("choose an output directory that preserves the input CSV")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(summary, ids, values)
    plot(args.output_dir / "distribution.png", args.title, ids, values[:, 2])


if __name__ == "__main__":
    main()
