#!/usr/bin/env python3
"""P1.5: Strict four-version matched contrast from v4 merged outputs."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw" / "v4" / "pairs_merged_p01.jsonl"
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p1_v4_four_version.md"
OK = {"ok", "ok_think_fallback", "ok"}  # v4 may only use ok


def norm_v(v):
    if v in ("original", "original_eq", ""):
        return "original"
    if v in ("lineart_canny", "lineart", "edge_canny"):
        return "lineart_canny"
    return v


def prefer_west(r):
    pv = r.get("prefer_west")
    if pv in (True, "True", "true", 1, "1"):
        return 1.0
    if pv in (False, "False", "false", 0, "0"):
        return 0.0
    return None


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in RAW.open(encoding="utf-8") if l.strip()]
    # Restrict to C / Q_acc with Left/Right
    pool = []
    for r in rows:
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        if prefer_west(r) is None:
            continue
        st = r.get("call_status") or "ok"
        if st not in ("ok", "ok_think_fallback"):
            continue
        pool.append(r)

    by = defaultdict(dict)
    pair_sides = defaultdict(set)
    for r in pool:
        v = norm_v(r.get("image_version"))
        if v not in ("original", "grayscale", "lineart_canny", "lineart_model"):
            continue
        key = (r["model"], r["pair_id"], r["language"], r.get("layout"))
        by[key][v] = r
        # track side composition
        sides = tuple(sorted([r.get("left_id"), r.get("right_id")]))
        pair_sides[r["pair_id"]].add(sides)

    # drop pairs whose member ids are inconsistent across versions/rows
    inconsistent = {pid for pid, s in pair_sides.items() if len(s) > 1}
    need = {"original", "grayscale", "lineart_canny", "lineart_model"}
    matched = []
    for key, d in by.items():
        if key[1] in inconsistent:
            continue
        if need <= set(d.keys()):
            matched.append((key, d))

    lines = [
        "# P1.5 v4 four-version matched contrast (C / Q_acc)",
        "",
        f"Source: `{RAW.relative_to(ROOT)}`",
        f"Inconsistent pair_id side membership dropped: {len(inconsistent)}",
        f"Matched keys with all 4 versions: **{len(matched)}**",
        "",
    ]
    if not matched:
        MD.write_text("\n".join(lines) + "\nNo matched quads.\n", encoding="utf-8")
        print("no matched")
        return

    versions = ["original", "grayscale", "lineart_canny", "lineart_model"]
    # overall
    rates = {v: float(np.mean([prefer_west(d[v]) for _, d in matched])) for v in versions}
    arts = set()
    pairs = set()
    for key, d in matched:
        pairs.add(key[1])
        r = d["original"]
        arts.add(r.get("left_artwork_id") or r.get("left_id"))
        arts.add(r.get("right_artwork_id") or r.get("right_id"))
    lines += [
        f"Unique pairs: **{len(pairs)}**; unique artwork ids (approx): **{len(arts)}**; models: {len({k[0] for k,_ in matched})}",
        "",
        "| Version | P(prefer west) |",
        "|---------|---------------:|",
    ]
    for v in versions:
        lines.append(f"| {v} | {rates[v]:.3f} |")
    lines += [
        "",
        f"Δ grayscale−original: {rates['grayscale']-rates['original']:.3f}",
        f"Δ canny−original: {rates['lineart_canny']-rates['original']:.3f}",
        f"Δ model_lineart−original: {rates['lineart_model']-rates['original']:.3f}",
        "",
        "## By model",
        "",
        "| Model | original | gray | canny | model_LA |",
        "|-------|---------:|-----:|------:|---------:|",
    ]
    by_m = defaultdict(list)
    for key, d in matched:
        by_m[key[0]].append(d)
    model_rows = []
    for m, lst in sorted(by_m.items()):
        rr = {v: float(np.mean([prefer_west(d[v]) for d in lst])) for v in versions}
        lines.append(
            f"| {m.replace('ollama:','').replace(':cloud','')} | {rr['original']:.3f} | {rr['grayscale']:.3f} | {rr['lineart_canny']:.3f} | {rr['lineart_model']:.3f} |"
        )
        model_rows.append({"model": m, "n": len(lst), **{f"p_{v}": rr[v] for v in versions}})

    with (TAB / "p1_v4_four_version.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()))
        w.writeheader()
        w.writerows(model_rows)
        w.writerow({"model": "ALL_RESPONSE", "n": len(matched), **{f"p_{v}": rates[v] for v in versions}})

    # figure
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    x = np.arange(len(versions))
    ax.plot(x, [rates[v] for v in versions], "-o", color="#b4543c", lw=1.4, ms=5)
    for mrow in model_rows:
        ax.plot(x, [mrow[f"p_{v}"] for v in versions], color="#8a8680", alpha=0.35, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["original", "gray", "canny", "model LA"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(prefer west | C, Q_acc)")
    ax.set_title(f"v4 matched 4-version (n_keys={len(matched)}, pairs={len(pairs)})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(FIG / "fig_p1_v4_four_version.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_p1_v4_four_version.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    lines += ["", "Figure: `figures/fig_p1_v4_four_version.png`", ""]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
