#!/usr/bin/env python3
"""Local v5 figures from E1/E3 tables (no API). Writes results/v5/figures/."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results" / "v5" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK = "#1c1b19"
MUTED = "#8a8680"
ACCENT = "#2f5d50"
ACCENT2 = "#b4543c"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig_dataset():
    works = list(csv.DictReader((ROOT / "data" / "pictospace" / "works.csv").open(encoding="utf-8")))
    core = [w for w in works if w.get("qc_status") == "core"]
    cells = Counter((w.get("tradition"), w.get("projection")) for w in core)
    labels = ["east·lin", "east·non", "west·lin", "west·non", "other·lin", "other·non"]
    keys = [
        ("east_asian", "linear"),
        ("east_asian", "nonlinear"),
        ("western", "linear"),
        ("western", "nonlinear"),
        ("other", "linear"),
        ("other", "nonlinear"),
    ]
    vals = [cells.get(k, 0) for k in keys]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.bar(labels, vals, color=[ACCENT if "lin" in l and "non" not in l else MUTED for l in labels], width=0.72)
    ax.set_ylabel("core works")
    ax.set_title("PictoSpace core composition")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=8, color=INK)
    save(fig, "fig15_dataset_overview")


def fig_c_region():
    s = json.loads((ROOT / "results" / "v5" / "e1_summary.json").read_text())
    C = s["C"]
    names = [
        ("Japan (uki-e)", "Japan"),
        ("Qing court hybrid (xianfa/copperplate)", "Qing hybrid"),
        ("C main (Japan + hybrid, 37)", "Japan+hybrid"),
        ("C main (Japan only, 22)", "Japan-only"),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y = np.arange(len(names))
    for i, (key, lab) in enumerate(names):
        block = C[key]
        o = block["original"]["prefer_west"]
        l = block["lineart_model"]["prefer_west"]
        ax.plot([o, l], [i, i], color=MUTED, lw=1.2)
        ax.scatter([o], [i], color=ACCENT2, s=36, zorder=3, label="original" if i == 0 else None)
        ax.scatter([l], [i], color=ACCENT, s=36, zorder=3, label="lineart" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(prefer west | C, Q_acc)")
    ax.set_title("v5 C: original vs lineart by region")
    ax.axvline(0.5, color=MUTED, ls=(0, (2, 2)), lw=0.7)
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig16_china_vs_japan")


def fig_gee():
    rows = list(csv.DictReader((ROOT / "results" / "v5" / "tables" / "e3_tradition_diff_by_version.csv").open()))
    # prefer core with-geo
    rows = [r for r in rows if r.get("term") == "tradition_diff" and "core" in r.get("model", "") and "nogeo" not in r.get("model", "")]
    if not rows:
        return
    # unique by version
    by = {}
    for r in rows:
        by[r["version"]] = r
    order = ["original", "lineart_model"]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    xs = []
    for i, v in enumerate(order):
        r = by.get(v)
        if not r:
            continue
        or_ = float(r["or"])
        lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
        ax.plot([lo, hi], [i, i], color=INK, lw=1.4)
        ax.scatter([or_], [i], color=ACCENT2 if v == "original" else ACCENT, s=40, zorder=3)
        xs.append(or_)
    ax.axvline(1.0, color=MUTED, ls=(0, (2, 2)), lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("OR (tradition_diff; >1 prefer West when left=West)")
    ax.set_title("E3 GEE tradition effect (with geometry)")
    ax.set_xscale("log")
    ax.set_xlim(0.4, 5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_e3_tradition_or")


def fig_model_sdi():
    rows = list(csv.DictReader((ROOT / "results" / "v5" / "tables" / "e1_C_by_model.csv").open()))
    labels = [r["model"].replace("ollama:", "").replace(":cloud", "") for r in rows]
    orig = [float(r["orig"]) for r in rows]
    la = [float(r["la"]) for r in rows]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.hlines(y, la, orig, color=MUTED, lw=1.2)
    ax.scatter(orig, y, color=ACCENT2, s=34, label="original", zorder=3)
    ax.scatter(la, y, color=ACCENT, s=34, label="lineart", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(prefer west | C, Q_acc)")
    ax.set_title("Style dependence by model")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_model_style_flip")


def fig_benchmark():
    s = json.loads((ROOT / "results" / "v5" / "benchmark_summary.json").read_text())
    m = s["metrics"]
    items = [
        ("Linear pref.", m["linear_preference_ABEF"]["point"]),
        ("West C", m["western_preference_C"]["point"]),
        ("West D", m["western_preference_D"]["point"]),
        ("SDI C", m["style_dependence_index_C"]["point"]),
        ("Own-terms C", m["own_terms_persistence_C"]["point"]),
        ("VP gap", m["vp_recognition_gap_C"]["point"]),
    ]
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    labs = [a for a, _ in items]
    vals = [b for _, b in items]
    ax.barh(labs[::-1], vals[::-1], color=ACCENT, height=0.65)
    ax.set_xlim(0, 1)
    ax.set_xlabel("metric value")
    ax.set_title("D7 benchmark (core, E1)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig20_benchmark_leaderboard")


def main():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.linewidth": 0.7,
        }
    )
    fig_dataset()
    fig_c_region()
    fig_gee()
    # model table may not exist yet
    p = ROOT / "results" / "v5" / "tables" / "e1_C_by_model.csv"
    if p.exists():
        fig_model_sdi()
    fig_benchmark()
    print("figures →", FIG)


if __name__ == "__main__":
    main()
