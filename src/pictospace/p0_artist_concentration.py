#!/usr/bin/env python3
"""Artist-concentration robustness for East Asian linear / Japan C.

a) Bootstrap CI clustering on Japan-side artist (resample artists).
b) Drop all Kitao Masayoshi works; recompute paired C style effect.

Reads existing pairs_e1_fixed.jsonl only (no new VLM calls).
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from pictospace.p0_paired_effects import (
    FIXED,
    OK,
    TAB,
    WORKS,
    build_pairs,
    filter_C,
    load_meta,
    load_rows,
    prefer_west_bool,
)

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "results" / "v5" / "p0_artist_concentration.md"
MASAYOSHI_RE = re.compile(r"Kitao\s+Masayoshi|北尾\s*政美|Masayoshi", re.I)


def artist_of(works: dict, sid: str) -> str:
    w = works.get(sid) or {}
    a = (w.get("artist") or "").strip() or "unknown"
    # normalize leading name tokens
    return a.split("(")[0].strip() or "unknown"


def east_artist(r, works: dict) -> str:
    if r.get("left_tradition") in ("east_asian", "east"):
        return artist_of(works, r["left_id"])
    return artist_of(works, r["right_id"])


def east_id(r) -> str:
    if r.get("left_tradition") in ("east_asian", "east"):
        return r["left_id"]
    return r["right_id"]


def paired_delta(matched) -> dict:
    if not matched:
        return {"n": 0, "orig": None, "lineart": None, "delta": None}
    o = [1.0 if prefer_west_bool(a) else 0.0 for _, a, _ in matched]
    l = [1.0 if prefer_west_bool(b) else 0.0 for _, _, b in matched]
    return {
        "n": len(matched),
        "orig": float(np.mean(o)),
        "lineart": float(np.mean(l)),
        "delta": float(np.mean(o) - np.mean(l)),
    }


def bootstrap_by_artist(matched, works: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Resample Japan-side artists with replacement; keep pairs whose east artist is drawn."""
    by_art = defaultdict(list)
    for item in matched:
        _, o, l = item
        by_art[east_artist(o, works)].append(item)
    arts = list(by_art.keys())
    if not arts:
        return {"n_artists": 0}
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        draw = [arts[rng.randrange(len(arts))] for _ in arts]
        keep = []
        for a in draw:
            keep.extend(by_art[a])
        if not keep:
            continue
        d = paired_delta(keep)["delta"]
        if d is not None:
            deltas.append(d)
    if not deltas:
        return {"n_artists": len(arts), "n_boot": 0}
    arr = np.array(deltas)
    return {
        "n_artists": len(arts),
        "n_boot": len(deltas),
        "delta_mean": float(arr.mean()),
        "ci95_lo": float(np.percentile(arr, 2.5)),
        "ci95_hi": float(np.percentile(arr, 97.5)),
        "artists": sorted(arts),
    }


def drop_masayoshi(matched, works: dict):
    kept = []
    dropped_pairs = set()
    for item in matched:
        _, o, _ = item
        eid = east_id(o)
        art = artist_of(works, eid)
        if MASAYOSHI_RE.search(art) or MASAYOSHI_RE.search((works.get(eid) or {}).get("title") or ""):
            dropped_pairs.add(o["pair_id"])
            continue
        kept.append(item)
    return kept, dropped_pairs


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    pairs_meta, works = load_meta()
    # attach artists into works already loaded
    rows_c = filter_C(rows, regions={"japan"}, exclude_mistral=False)
    matched, _missing, _nkeys = build_pairs(rows_c)
    # filter_C already restricts to Q_acc
    matched_acc = matched
    base = paired_delta(matched_acc)
    boot = bootstrap_by_artist(matched_acc, works)
    kept, dropped = drop_masayoshi(matched_acc, works)
    drop = paired_delta(kept)

    # artist counts among Japan linear works (dataset cell)
    ea_lin = [
        w
        for w in works.values()
        if w.get("tradition") in ("east_asian", "east")
        and w.get("projection") == "linear"
        and w.get("qc_status") in ("core", "extended")
        and w.get("hold") != "yes"
    ]
    counts = defaultdict(int)
    for w in ea_lin:
        counts[artist_of(works, w["sample_id"])] += 1
    top = sorted(counts.items(), key=lambda x: -x[1])[:15]

    out = {
        "japan_C_Q_acc_base": base,
        "artist_bootstrap": {k: v for k, v in boot.items() if k != "artists"},
        "artists": boot.get("artists") or [],
        "drop_masayoshi": {
            **drop,
            "dropped_pair_ids": sorted(dropped),
            "n_dropped_pairs": len(dropped),
        },
        "ea_linear_artist_counts_top": top,
    }
    (TAB / "p0_artist_concentration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# Artist concentration robustness (EA linear / Japan C)",
        "",
        "East Asian linear cell may exceed 4 works per artist; report these checks.",
        "",
        "## Dataset: EA linear artist counts (top)",
        "",
        "| artist | n |",
        "|---|---:|",
    ]
    for a, n in top:
        md.append(f"| {a[:60]} | {n} |")
    md += [
        "",
        "## a) Bootstrap CI by Japan-side artist (Japan C, Q_acc, paired orig−lineart Δ prefer_west)",
        "",
        f"- Base Δ: **{(base.get('delta') or 0):.3f}** (orig {(base.get('orig') or 0):.3f} → lineart {(base.get('lineart') or 0):.3f}, n={base.get('n')})",
        f"- Artists in matched set: **{boot.get('n_artists')}**",
        f"- Bootstrap mean Δ: **{(boot.get('delta_mean') or 0):.3f}**",
        f"- 95% CI: **[{(boot.get('ci95_lo') or 0):.3f}, {(boot.get('ci95_hi') or 0):.3f}]** ({boot.get('n_boot')} resamples)",
        "",
        "## b) Drop Kitao Masayoshi (北尾政美)",
        "",
        f"- Dropped pairs: **{len(dropped)}**",
        f"- Remaining Δ: **{(drop.get('delta') or 0):.3f}** (orig {(drop.get('orig') or 0):.3f} → lineart {(drop.get('lineart') or 0):.3f}, n={drop.get('n')})",
        "",
        "Source: `pairs_e1_fixed.jsonl` via `p0_paired_effects` filters.",
        "",
    ]
    MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(out, indent=2)[:1200])
    print("wrote", MD)


if __name__ == "__main__":
    main()
