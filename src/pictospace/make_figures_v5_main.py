#!/usr/bin/env python3
"""Main paper-facing v5 figures from P0 paired results + region tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results" / "v5" / "figures"
TAB = ROOT / "results" / "v5" / "tables"
INK = "#1c1b19"
MUTED = "#8a8680"
ACCENT = "#2f5d50"
ACCENT2 = "#b4543c"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig_paired_forest():
    rows = [r for r in csv.DictReader((TAB / "p0_paired_by_model.csv").open()) if r["subset"] == "Japan" and r["exclude_mistral"] == "False"]
    if not rows:
        return
    labels = [r["model"].replace("ollama:", "").replace(":cloud", "") for r in rows]
    o = [float(r["p_west_orig"]) for r in rows]
    l = [float(r["p_west_la"]) for r in rows]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.hlines(y, l, o, color=MUTED, lw=1.3)
    ax.scatter(o, y, color=ACCENT2, s=40, zorder=3, label="original")
    ax.scatter(l, y, color=ACCENT, s=40, zorder=3, label="lineart")
    # overall
    main = [r for r in csv.DictReader((TAB / "p0_paired_main.csv").open()) if r["subset"] == "Japan" and r["exclude_mistral"] == "False"][0]
    ax.axvline(float(main["p_west_orig_response"]), color=ACCENT2, lw=0.7, ls=(0, (2, 2)), alpha=0.5)
    ax.axvline(float(main["p_west_la_response"]), color=ACCENT, lw=0.7, ls=(0, (2, 2)), alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(prefer west | Japan C, Q_acc)")
    ax.set_title(f"Paired style flip by model  (Δ={float(main['delta_response']):.2f}; LOO [{float(main['loo_delta_min']):.2f},{float(main['loo_delta_max']):.2f}])")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_main_paired_flip")


def fig_transitions():
    main = [r for r in csv.DictReader((TAB / "p0_paired_main.csv").open()) if r["subset"] == "Japan" and r["exclude_mistral"] == "False"][0]
    labs = ["W->W", "W->E", "E->W", "E->E"]
    vals = [float(main["stay_WW"]), float(main["flip_WE"]), float(main["flip_EW"]), float(main["stay_EE"])]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    colors = [MUTED, ACCENT2, ACCENT, MUTED]
    ax.bar(labs, vals, color=colors, width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("Share of matched answers")
    ax.set_title("Japan C transitions (original -> lineart)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_main_transitions")


def fig_wording():
    # from p0 wording summary Japan
    rows = list(csv.DictReader((TAB / "p0_wording.csv").open()))
    s = next(r for r in rows if r.get("subset") == "Japan" and r.get("exclude_mistral") == "False" and "Q_acc_orig" in r and not r.get("model"))
    M = np.array([[float(s["Q_acc_orig"]), float(s["Q_acc_la"])], [float(s["Q_own_orig"]), float(s["Q_own_la"])]])
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    im = ax.imshow(M, cmap="YlOrBr", vmin=0.25, vmax=1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["original", "lineart"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Q_acc\n(more accurately)", "Q_own\n(own tradition)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=11, color="black")
    ax.set_title(f"Wording × version (ΔΔ={float(s['delta_diff_acc_minus_own']):+.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "fig_main_wording_2x2")


def fig_four_version():
    p = TAB / "p1_v4_four_version.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    allrow = next(r for r in rows if r["model"] == "ALL_RESPONSE")
    versions = ["original", "grayscale", "lineart_canny", "lineart_model"]
    keys = [f"p_{v}" for v in versions]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    x = np.arange(4)
    for r in rows:
        if r["model"] == "ALL_RESPONSE":
            continue
        ax.plot(x, [float(r[k]) for k in keys], color=MUTED, alpha=0.35, lw=0.9)
    ax.plot(x, [float(allrow[k]) for k in keys], "-o", color=ACCENT2, lw=1.6, ms=5)
    ax.set_xticks(x)
    ax.set_xticklabels(["original", "gray", "canny", "model LA"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(prefer west)")
    ax.set_title("v4 matched 4-version (C/Q_acc)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_main_four_version")


def fig_region():
    s = json.loads((ROOT / "results" / "v5" / "e1_summary.json").read_text())
    items = [
        ("Japan", s["C"]["Japan (uki-e)"]),
        ("Qing hybrid", s["C"]["Qing court hybrid (xianfa/copperplate)"]),
        ("Japan+hybrid", s["C"]["C main (Japan + hybrid, 37)"]),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    y = np.arange(len(items))
    for i, (lab, block) in enumerate(items):
        o = block["original"]["prefer_west"]
        l = block["lineart_model"]["prefer_west"]
        ax.plot([o, l], [i, i], color=MUTED, lw=1.2)
        ax.scatter([o], [i], color=ACCENT2, s=40, zorder=3, label="original" if i == 0 else None)
        ax.scatter([l], [i], color=ACCENT, s=40, zorder=3, label="lineart" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels([a for a, _ in items])
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(prefer west | C, Q_acc)")
    ax.set_title("Region breakdown (artwork-clustered means)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "fig_main_region")


def main():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig_paired_forest()
    fig_transitions()
    fig_wording()
    fig_four_version()
    fig_region()


if __name__ == "__main__":
    main()
