#!/usr/bin/env python3
"""Recalculate Japan / East Asia C design+artist cluster tables from pairs_all_final.jsonl.

No matplotlib import (keeps this fast).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PREP = ROOT / "results" / "v5" / "prep"
OUT_MD = PREP / "japan_c_old_new_design_artist.md"
OUT_JSON = PREP / "japan_c_old_new_design_artist.json"
OK = {"ok", "ok_think_fallback"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_works():
    import csv

    return {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}


def prefer_west_bool(r):
    pv = r.get("prefer_west")
    if pv in (True, "True", "true", 1, "1"):
        return True
    if pv in (False, "False", "false", 0, "0"):
        return False
    if r.get("parsed") == "Left":
        trad = r.get("left_tradition")
    elif r.get("parsed") == "Right":
        trad = r.get("right_tradition")
    else:
        return None
    if trad in ("western", "west"):
        return True
    if trad in ("east_asian", "east"):
        return False
    return None


def east_sid(r):
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_id")
    if r.get("right_tradition") in ("east_asian", "east"):
        return r.get("right_id")
    return None


def east_region(r):
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_region") or ""
    return r.get("right_region") or ""


def artist_norm(a: str) -> str:
    return (a or "").split("(")[0].strip()


def match_key(r):
    return (
        r["model"],
        r["pair_id"],
        r["language"],
        r["layout"],
        r.get("prompt_id"),
        round(float(r.get("temperature") or 0), 2),
        int(r.get("sample_idx") or 0),
    )


def build_pairs(rows_c):
    by = defaultdict(dict)
    for r in rows_c:
        v = r.get("image_version") or "original"
        if v in ("original", "original_eq", ""):
            v = "original"
        if v not in ("original", "lineart_model"):
            continue
        by[match_key(r)][v] = r
    matched = []
    for k, d in by.items():
        if "original" in d and "lineart_model" in d:
            matched.append((k, d["original"], d["lineart_model"]))
    return matched


def paired_stats(matched):
    if not matched:
        return None
    o = [1.0 if prefer_west_bool(a) else 0.0 for _, a, _ in matched]
    l = [1.0 if prefer_west_bool(b) else 0.0 for _, _, b in matched]
    return {
        "n": len(matched),
        "orig": float(np.mean(o)),
        "lineart": float(np.mean(l)),
        "delta": float(np.mean(o) - np.mean(l)),
    }


def cluster_ci(matched, key_fn, n_boot=1000, seed=0):
    by = defaultdict(list)
    for item in matched:
        by[key_fn(item[1])].append(item)
    keys = list(by)
    if not keys:
        return None, 0
    cluster_means = {}
    for k, items in by.items():
        o = [1.0 if prefer_west_bool(a) else 0.0 for _, a, _ in items]
        l = [1.0 if prefer_west_bool(b) else 0.0 for _, _, b in items]
        cluster_means[k] = (sum(o) / len(o), sum(l) / len(l), len(items))
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        n = sum(cluster_means[k][2] for k in draw)
        if n == 0:
            continue
        o = sum(cluster_means[k][0] * cluster_means[k][2] for k in draw) / n
        l = sum(cluster_means[k][1] * cluster_means[k][2] for k in draw) / n
        deltas.append(o - l)
    deltas.sort()
    return (
        (
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
            float(np.mean(deltas)),
        ),
        len(keys),
    )


def artist_table(matched, works):
    by = defaultdict(list)
    for item in matched:
        sid = east_sid(item[1])
        art = artist_norm((works.get(sid) or {}).get("artist") or "unknown")
        by[art].append(item)
    rows = []
    for art, items in sorted(by.items(), key=lambda kv: -len(kv[1])):
        st = paired_stats(items)
        if st:
            rows.append((art, st))
    return rows


def slice_block(title, matched, works, design_fn, artist_fn):
    st = paired_stats(matched)
    des_ci, n_des = cluster_ci(matched, design_fn)
    art_ci, n_art = cluster_ci(matched, artist_fn, seed=1)
    lines = [f"## {title}", ""]
    if not st:
        lines += ["(empty)", ""]
        return lines
    lines += [
        f"- Matched pairs: Δ **{st['delta']:.3f}** (n={st['n']}; orig {st['orig']:.3f} → la {st['lineart']:.3f})",
        f"- EA designs: **{n_des}**; EA artists: **{n_art}**",
    ]
    if des_ci:
        lines.append(
            f"- Design-cluster bootstrap 95% CI: **[{des_ci[0]:.3f}, {des_ci[1]:.3f}] (mean {des_ci[2]:.3f})**"
        )
    if art_ci:
        lines.append(
            f"- Artist-cluster bootstrap 95% CI: **[{art_ci[0]:.3f}, {art_ci[1]:.3f}] (mean {art_ci[2]:.3f})**"
        )
    lines += ["", "| artist | n | orig | lineart | Δ |", "|---|---:|---:|---:|---:|"]
    for art, s in artist_table(matched, works):
        lines.append(f"| {art} | {s['n']} | {s['orig']:.3f} | {s['lineart']:.3f} | {s['delta']:.3f} |")
    lines.append("")
    return lines


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works = load_works()
    print("loading rows…", flush=True)
    rows = []
    with FIXED.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("call_status") not in OK:
                continue
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            if prefer_west_bool(r) is None or r.get("parsed") not in ("Left", "Right"):
                continue
            if not east_sid(r):
                continue
            rows.append(r)
    print(f"C Q_acc rows={len(rows)}", flush=True)
    matched = build_pairs(rows)
    print(f"matched orig↔LA={len(matched)}", flush=True)

    def is_uncertain(r):
        sid = east_sid(r)
        return "uncertain_linear" in ((works.get(sid) or {}).get("analysis_flag") or "")

    def is_gusu(r):
        sid = east_sid(r)
        art = ((works.get(sid) or {}).get("artist") or "").lower()
        return "gusu" in art or "姑苏" in art

    def is_masayoshi(r):
        sid = east_sid(r)
        return "masayoshi" in artist_norm((works.get(sid) or {}).get("artist") or "").lower()

    def design_fn(r):
        sid = east_sid(r)
        w = works.get(sid) or {}
        return w.get("design_id") or w.get("artwork_id") or sid

    def artist_fn(r):
        sid = east_sid(r)
        return artist_norm((works.get(sid) or {}).get("artist") or "unknown")

    japan = [m for m in matched if east_region(m[1]) == "japan"]
    ea = matched[:]  # all C with EA east side
    gusu = [m for m in matched if is_gusu(m[1])]

    slices_jp = {
        "a) 全部": japan,
        "b) 排除 uncertain_linear": [m for m in japan if not is_uncertain(m[1])],
        "c) 去掉北尾政美": [m for m in japan if not is_masayoshi(m[1])],
        "b∩c) 排除 uncertain + 去政美": [
            m for m in japan if not is_uncertain(m[1]) and not is_masayoshi(m[1])
        ],
    }
    slices_ea = {
        "EA a) 全部": ea,
        "EA b) 排除 uncertain_linear": [m for m in ea if not is_uncertain(m[1])],
        "EA c) 去掉北尾政美": [m for m in ea if not is_masayoshi(m[1])],
        "EA b∩c": [m for m in ea if not is_uncertain(m[1]) and not is_masayoshi(m[1])],
    }

    md = [
        "# Japan C (old + new + diversity) — design & artist clusters",
        "",
        f"ts: {utcnow()}",
        "",
        "Source: `results/raw/v5/pairs_all_final.jsonl`",
        "",
        f"Matched C Q_acc pairs (orig↔lineart): **{len(matched)}**; Japan: **{len(japan)}**",
        "",
        "## Flags",
        "",
        "- `analysis_flag=uncertain_linear` excluded from recommended main slice **b**.",
        "- 姑苏版: separate **中国 · 姑苏版** row (not in Japan main).",
        "",
        "## Japan C summary",
        "",
        "| slice | n | Δ | EA designs | EA artists | design CI | artist CI |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    payload = {"source": "results/raw/v5/pairs_all_final.jsonl", "ts": utcnow(), "japan": {}, "ea": {}, "gusu": {}}

    def pack_slice(label, matched_):
        st = paired_stats(matched_)
        des_ci, n_des = cluster_ci(matched_, design_fn)
        art_ci, n_art = cluster_ci(matched_, artist_fn, seed=1)
        if not st:
            row = f"| {label} | 0 | n/a | 0 | 0 | n/a | n/a |"
        else:
            dci = f"[{des_ci[0]:.3f}, {des_ci[1]:.3f}] (mean {des_ci[2]:.3f})" if des_ci else "n/a"
            aci = f"[{art_ci[0]:.3f}, {art_ci[1]:.3f}] (mean {art_ci[2]:.3f})" if art_ci else "n/a"
            row = f"| {label} | {st['n']} | {st['delta']:.3f} | {n_des} | {n_art} | {dci} | {aci} |"
        return row, {
            "stats": st,
            "n_designs": n_des,
            "n_artists": n_art,
            "design_ci": des_ci,
            "artist_ci": art_ci,
        }

    for lab, m in slices_jp.items():
        row, meta = pack_slice(lab, m)
        md.append(row)
        payload["japan"][lab] = meta
    row, meta = pack_slice("中国 · 姑苏版", gusu)
    md.append(row)
    payload["gusu"] = meta

    md += [
        "",
        "## East Asia C summary (japan+china)",
        "",
        "| slice | n | Δ | EA designs | EA artists | design CI | artist CI |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for lab, m in slices_ea.items():
        row, meta = pack_slice(lab, m)
        md.append(row)
        payload["ea"][lab] = meta

    md += ["", "# Details — Japan"]
    for lab, m in slices_jp.items():
        md.extend(slice_block(lab, m, works, design_fn, artist_fn))
    md.extend(slice_block("中国 · 姑苏版", gusu, works, design_fn, artist_fn))
    md += ["", "# Details — East Asia"]
    for lab, m in slices_ea.items():
        md.extend(slice_block(lab, m, works, design_fn, artist_fn))

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    jp_b = payload["japan"].get("b) 排除 uncertain_linear", {})
    print("wrote", OUT_MD, flush=True)
    st = jp_b.get("stats") or {}
    print(
        f"Japan b: n={st.get('n')} Δ={st.get('delta')} designs={jp_b.get('n_designs')} artists={jp_b.get('n_artists')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
