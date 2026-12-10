#!/usr/bin/env python3
"""P3 free offline robustness on pairs_e1_fixed (no API).

- Layout (LR/RL) & language splits for Japan C Q_acc
- Per-model paired Δ
- Q_vp paired flip (same matching)
- Weak-Japan-only (exclude 4 strong flippers from forest)
- West / hybrid per-artwork forests
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pictospace.p0_paired_effects import (
    MISTRAL,
    build_pairs,
    east_region,
    east_west_ids,
    filter_C,
    load_rows,
    prefer_west_bool,
    summarize_matched,
    transition,
)

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p3_robustness.md"

# From fig_main_japan_forest / prior forest
STRONG_JP = {"aic_15804", "aic_180070", "aic_24393", "cleveland_152527"}
WEAK_JP = {"aic_19493", "aic_9859", "aic_9862"}


def filter_prompt(rows, prompt_id: str):
    return [r for r in rows if r.get("prompt_id") == prompt_id]


def matched_delta(matched):
    s = summarize_matched(matched, equal_model=False)
    return s


def split_matched(matched, key_fn):
    buckets = defaultdict(list)
    for item in matched:
        k, o, l = item
        buckets[key_fn(k, o, l)].append(item)
    out = {}
    for k, items in sorted(buckets.items(), key=lambda x: str(x[0])):
        out[k] = matched_delta(items)
    return out


def artwork_forest(matched, side="east"):
    by = defaultdict(list)
    for _, o, l in matched:
        e_id, w_id, e_art, w_art = east_west_ids(o)
        art = e_art if side == "east" else w_art
        d = (1.0 if prefer_west_bool(o) else 0.0) - (1.0 if prefer_west_bool(l) else 0.0)
        by[art].append(d)
    rng = np.random.default_rng(0)
    rows = []
    for art, deltas in sorted(by.items(), key=lambda x: np.mean(x[1]), reverse=True):
        arr = np.asarray(deltas, float)
        boots = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(1500)])
        rows.append(
            {
                "artwork_id": art,
                "n_pairs": int(len(arr)),
                "delta_mean": float(arr.mean()),
                "ci_lo": float(np.quantile(boots, 0.025)),
                "ci_hi": float(np.quantile(boots, 0.975)),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def forest_fig(rows, name, title, xlabel):
    if not rows:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, max(3.0, 0.42 * len(rows) + 1)))
    ys = np.arange(len(rows))
    ax.hlines(ys, [r["ci_lo"] for r in rows], [r["ci_hi"] for r in rows], color="#2c3e50", lw=1.5)
    ax.plot([r["delta_mean"] for r in rows], ys, "o", color="#c0392b", ms=6)
    ax.axvline(0, color="#7f8c8d", ls="--", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["artwork_id"] for r in rows], fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


def bar_splits(splits: dict, name, title):
    FIG.mkdir(parents=True, exist_ok=True)
    labels, deltas, ns = [], [], []
    for k, s in splits.items():
        if not s:
            continue
        labels.append(str(k))
        deltas.append(s["delta"])
        ns.append(s["n_matched"])
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, deltas, color="#2980b9", width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Δ prefer_west (orig − lineart)")
    ax.set_title(title)
    for i, (d, n) in enumerate(zip(deltas, ns)):
        ax.text(i, d + 0.01, f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(min(0, min(deltas) - 0.05), max(deltas) + 0.12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


def fmt_s(s):
    if not s:
        return "n/a"
    return (
        f"n={s['n_matched']}  {s['p_west_orig']:.3f}→{s['p_west_la']:.3f}  "
        f"Δ={s['delta']:.3f}  W->E={s['flip_WE']:.3f}  E->W={s['flip_EW']:.3f}"
    )


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()

    # --- Japan C Q_acc ex-mistral baseline ---
    base = filter_C(rows, regions={"japan"}, exclude_mistral=True)
    matched, missing, nkeys = build_pairs(base)
    overall = matched_delta(matched)

    by_layout = split_matched(matched, lambda k, o, l: o.get("layout") or k[3])
    by_lang = split_matched(matched, lambda k, o, l: o.get("language") or k[2])
    by_model = split_matched(matched, lambda k, o, l: k[0].replace("ollama:", "").replace(":cloud", ""))
    by_ll = split_matched(
        matched,
        lambda k, o, l: f"{o.get('language')}|{o.get('layout')}",
    )

    # --- Weak / strong Japan subsets ---
    def filter_east_arts(items, allow):
        out = []
        for item in items:
            _, o, l = item
            _, _, e_art, _ = east_west_ids(o)
            if e_art in allow:
                out.append(item)
        return out

    strong_m = filter_east_arts(matched, STRONG_JP)
    weak_m = filter_east_arts(matched, WEAK_JP)
    s_strong = matched_delta(strong_m)
    s_weak = matched_delta(weak_m)

    # --- Q_vp Japan paired ---
    # reuse filter_C but swap prompt
    def filter_C_prompt(prompt_id, regions=None, exclude_mistral=True):
        out = []
        for r in rows:
            if r.get("call_status") not in {"ok", "ok_think_fallback"}:
                continue
            if r.get("type") != "C" or r.get("qc_status") != "core":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            if r.get("prompt_id") != prompt_id:
                continue
            if exclude_mistral and r.get("model") == MISTRAL:
                continue
            er = east_region(r)
            if regions is not None and er not in regions:
                continue
            # for Q_vp prefer_west may still be set from chosen tradition
            if prefer_west_bool(r) is None:
                continue
            if r.get("parsed") not in ("Left", "Right"):
                continue
            out.append(r)
        return out

    vp_rows = filter_C_prompt("Q_vp", regions={"japan"}, exclude_mistral=True)
    vp_matched, vp_miss, _ = build_pairs(vp_rows)
    s_vp = matched_delta(vp_matched)

    own_rows = filter_C_prompt("Q_own", regions={"japan"}, exclude_mistral=True)
    own_matched, _, _ = build_pairs(own_rows)
    s_own = matched_delta(own_matched)

    # --- Forests ---
    west_forest = artwork_forest(matched, side="west")
    write_csv(TAB / "p3_west_artwork_forest.csv", west_forest)
    forest_fig(
        west_forest,
        "fig_p3_west_forest",
        "Per-West-artwork style flip (Japan C, Q_acc, ex-mistral)",
        "Δ prefer_west (original − lineart)",
    )

    hy_only = filter_C(rows, regions={"china_court_hybrid"}, exclude_mistral=True)
    hy_matched, _, _ = build_pairs(hy_only)
    hy_forest = artwork_forest(hy_matched, side="east")
    write_csv(TAB / "p3_hybrid_artwork_forest.csv", hy_forest)
    forest_fig(
        hy_forest,
        "fig_p3_hybrid_forest",
        "Per-hybrid-artwork style flip (C, Q_acc, ex-mistral)",
        "Δ prefer_west (original − lineart)",
    )

    # tables
    split_rows = []
    for kind, splits in (
        ("layout", by_layout),
        ("language", by_lang),
        ("model", by_model),
        ("lang_layout", by_ll),
    ):
        for k, s in splits.items():
            if not s:
                continue
            split_rows.append(
                {
                    "slice": kind,
                    "level": k,
                    "n_matched": s["n_matched"],
                    "p_west_orig": s["p_west_orig"],
                    "p_west_la": s["p_west_la"],
                    "delta": s["delta"],
                    "flip_WE": s["flip_WE"],
                    "flip_EW": s["flip_EW"],
                }
            )
    write_csv(TAB / "p3_japan_splits.csv", split_rows)
    bar_splits(by_layout, "fig_p3_by_layout", "Japan C Q_acc Δ by layout")
    bar_splits(by_lang, "fig_p3_by_language", "Japan C Q_acc Δ by language")
    bar_splits(by_model, "fig_p3_by_model", "Japan C Q_acc Δ by model")

    prompt_rows = [
        {
            "prompt": "Q_acc",
            "n_matched": overall["n_matched"],
            "delta": overall["delta"],
            "flip_WE": overall["flip_WE"],
            "flip_EW": overall["flip_EW"],
            "p_west_orig": overall["p_west_orig"],
            "p_west_la": overall["p_west_la"],
        },
        {
            "prompt": "Q_own",
            "n_matched": s_own["n_matched"],
            "delta": s_own["delta"],
            "flip_WE": s_own["flip_WE"],
            "flip_EW": s_own["flip_EW"],
            "p_west_orig": s_own["p_west_orig"],
            "p_west_la": s_own["p_west_la"],
        },
        {
            "prompt": "Q_vp",
            "n_matched": s_vp["n_matched"],
            "delta": s_vp["delta"],
            "flip_WE": s_vp["flip_WE"],
            "flip_EW": s_vp["flip_EW"],
            "p_west_orig": s_vp["p_west_orig"],
            "p_west_la": s_vp["p_west_la"],
        },
    ]
    write_csv(TAB / "p3_prompt_compare.csv", prompt_rows)
    bar_splits(
        {r["prompt"]: {"delta": r["delta"], "n_matched": r["n_matched"]} for r in prompt_rows},
        "fig_p3_by_prompt",
        "Japan C paired Δ by prompt (ex-mistral)",
    )

    sens = [
        {"subset": "all_japan", **{k: overall[k] for k in ("n_matched", "delta", "flip_WE", "flip_EW", "p_west_orig", "p_west_la")}},
        {"subset": "strong4", **{k: s_strong[k] for k in ("n_matched", "delta", "flip_WE", "flip_EW", "p_west_orig", "p_west_la")}},
        {"subset": "weak3", **{k: s_weak[k] for k in ("n_matched", "delta", "flip_WE", "flip_EW", "p_west_orig", "p_west_la")}},
    ]
    write_csv(TAB / "p3_strong_weak.csv", sens)

    # transition detail for Q_vp
    vp_trans = Counter(transition(o, l)[0] for _, o, l in vp_matched)

    lines = [
        "# P3 offline robustness (Japan C, ex-mistral unless noted)",
        "",
        "## Overall Q_acc",
        f"- {fmt_s(overall)}  (missing one version: {missing})",
        "",
        "## By layout",
    ]
    for k, s in by_layout.items():
        lines.append(f"- **{k}**: {fmt_s(s)}")
    lines += ["", "## By language"]
    for k, s in by_lang.items():
        lines.append(f"- **{k}**: {fmt_s(s)}")
    lines += ["", "## By model"]
    for k, s in by_model.items():
        lines.append(f"- **{k}**: {fmt_s(s)}")
    lines += ["", "## Language × layout"]
    for k, s in by_ll.items():
        lines.append(f"- **{k}**: {fmt_s(s)}")
    lines += [
        "",
        "## Prompt compare (paired prefer_west)",
        f"- **Q_acc**: {fmt_s(overall)}",
        f"- **Q_own**: {fmt_s(s_own)}",
        f"- **Q_vp**: {fmt_s(s_vp)}  (transitions {dict(vp_trans)})",
        "",
        "## Strong vs weak Japan artworks",
        f"- Strong4 {sorted(STRONG_JP)}: {fmt_s(s_strong)}",
        f"- Weak3 {sorted(WEAK_JP)}: {fmt_s(s_weak)}",
        "",
        "## Forests",
        f"- West artworks: `tables/p3_west_artwork_forest.csv`, `figures/fig_p3_west_forest.*` (n={len(west_forest)})",
        f"- Hybrid east artworks: `tables/p3_hybrid_artwork_forest.csv`, `figures/fig_p3_hybrid_forest.*` (n={len(hy_forest)}; matched={len(hy_matched)})",
        "",
        "**Read:** Layout/language should both keep a large Δ if the style flip is not a position artifact. "
        "Q_vp Δ vs Q_acc speaks to whether the flip is accuracy-framing-specific. "
        "Weak3 tests whether the headline is only the 4 high-Δ works.",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
