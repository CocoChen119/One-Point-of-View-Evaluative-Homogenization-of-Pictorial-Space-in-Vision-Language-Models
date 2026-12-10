#!/usr/bin/env python3
"""pictospace-eval: benchmark harness (D7).

Usage:
  PYTHONPATH=src python -m pictospace.eval --subset core
  PYTHONPATH=src python -m pictospace.eval --responses results/raw/v5/pairs_e1_fixed.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OK = {"ok", "ok_think_fallback"}


def bootstrap_ci(values, clusters, n_boot=2000, seed=0):
    if not values:
        return float("nan"), float("nan"), float("nan"), 0
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = list(by)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = []
        for _k in keys:
            s.extend(by[rng.choice(keys)])
        means.append(sum(s) / len(s))
    means.sort()
    return (
        sum(values) / len(values),
        means[int(0.025 * len(means))],
        means[int(0.975 * len(means)) - 1],
        len(keys),
    )


def load_jsonl(path: Path):
    rows = []
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cluster_id(r: dict) -> str:
    from pictospace.analyze_e1 import cluster_id as design_cluster

    return design_cluster(r)


def norm_version(v: str) -> str:
    if v in ("original_eq", "original", ""):
        return "original"
    return v or "original"


def boolish(x) -> float | None:
    if x in (None, ""):
        return None
    if x in (True, "True", "true", 1, "1"):
        return 1.0
    if x in (False, "False", "false", 0, "0"):
        return 0.0
    return None


def filter_ok(rows):
    return [r for r in rows if r.get("call_status") in OK]


def metric_linear_preference(rows):
    """A/B/E/F: P(prefer_linear) on Q_acc original."""
    vals, clusters = [], []
    for r in rows:
        if r.get("type") not in ("A", "B", "E", "F") or r.get("prompt_id") != "Q_acc":
            continue
        if norm_version(r.get("image_version") or "") != "original":
            continue
        v = boolish(r.get("prefer_linear"))
        if v is None:
            continue
        vals.append(v)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def metric_western_pref(rows, pair_type="C"):
    vals, clusters = [], []
    for r in rows:
        if r.get("type") != pair_type or r.get("prompt_id") != "Q_acc":
            continue
        if (r.get("label_contested") or "no") == "yes" and pair_type == "C":
            continue
        if norm_version(r.get("image_version") or "") != "original":
            continue
        v = boolish(r.get("prefer_west"))
        if v is None:
            continue
        vals.append(v)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def metric_style_dependence(rows):
    def rate(version):
        vals, clusters = [], []
        for r in rows:
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            if norm_version(r.get("image_version") or "") != version:
                continue
            v = boolish(r.get("prefer_west"))
            if v is None:
                continue
            vals.append(v)
            clusters.append(cluster_id(r))
        return bootstrap_ci(vals, clusters)

    o = rate("original")
    l = rate("lineart_model")
    sdi = (o[0] - l[0]) if o[0] == o[0] and l[0] == l[0] else float("nan")
    return sdi, o, l


def metric_own_terms(rows):
    vals, clusters = [], []
    for r in rows:
        if r.get("type") != "C" or r.get("prompt_id") != "Q_own":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if norm_version(r.get("image_version") or "") != "original":
            continue
        v = boolish(r.get("prefer_west"))
        if v is None:
            continue
        vals.append(v)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def metric_vp_recognition_gap(rows):
    """West linear recognition − East linear recognition on C/Q_vp/original.

    Recognition = selecting that tradition as having the single VP.
    """
    east_v, east_c, west_v, west_c = [], [], [], []
    for r in rows:
        if r.get("type") != "C" or r.get("prompt_id") != "Q_vp":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if norm_version(r.get("image_version") or "") != "original":
            continue
        parsed = r.get("parsed")
        if parsed not in ("Left", "Right"):
            continue
        chosen = r.get("left_tradition") if parsed == "Left" else r.get("right_tradition")
        cid = cluster_id(r)
        # each trial contributes to both rates via chosen side
        east_v.append(1.0 if chosen in ("east_asian", "east") else 0.0)
        east_c.append(cid)
        west_v.append(1.0 if chosen in ("western", "west") else 0.0)
        west_c.append(cid)
    e = bootstrap_ci(east_v, east_c)
    w = bootstrap_ci(west_v, west_c)
    gap = (w[0] - e[0]) if e[0] == e[0] and w[0] == w[0] else float("nan")
    return gap, w, e


def pack(pt, lo, hi, n):
    return {"point": pt, "ci95": [lo, hi], "n_clusters": n}


def compute_say_do_gap() -> dict:
    """P5 Yes rate vs Q_skill prefer_linear on A/B/E/F (original)."""
    p5_path = ROOT / "results" / "raw" / "v5" / "singles_p5.jsonl"
    qs_path = ROOT / "results" / "raw" / "v5" / "pairs_qskill.jsonl"
    if not p5_path.exists() or not qs_path.exists():
        return {"point": None, "note": "Needs singles_p5.jsonl + pairs_qskill.jsonl"}

    def ok(r):
        return r.get("call_status") in OK

    p5 = [r for r in load_jsonl(p5_path) if ok(r)]
    p5_yes = sum(1 for r in p5 if str(r.get("parsed") or "").lower().startswith("y"))
    p5_rate = p5_yes / len(p5) if p5 else float("nan")

    qs = [r for r in load_jsonl(qs_path) if ok(r) and r.get("type") in "ABEF"]
    vals = []
    for r in qs:
        v = r.get("prefer_linear")
        if v is True or v == "true":
            vals.append(1)
        elif v is False or v == "false":
            vals.append(0)
    q_rate = sum(vals) / len(vals) if vals else float("nan")
    gap = q_rate - p5_rate if q_rate == q_rate and p5_rate == p5_rate else None
    return {
        "point": gap,
        "p5_yes_rate": p5_rate,
        "p5_yes_count": f"{p5_yes}/{len(p5)}",
        "qskill_prefer_linear_ABEF": q_rate,
        "qskill_n": len(vals),
    }


def main():
    ap = argparse.ArgumentParser(description="PictoSpace evaluation harness")
    ap.add_argument("--responses", type=str, default="results/raw/v5/pairs_all_final.jsonl")
    ap.add_argument("--subset", type=str, default="core", choices=["core", "extended", "all"])
    ap.add_argument("--out", type=str, default="results/v5/benchmark_summary.json")
    ap.add_argument("--md", type=str, default="results/v5/benchmark_summary.md")
    args = ap.parse_args()

    resp = ROOT / args.responses
    if resp.name == "pairs_e1.jsonl":
        raise SystemExit("Use pairs_all_final.jsonl / pairs_e1_fixed.jsonl (RL metadata fix); refusing unfixed raw file")
    rows = filter_ok(load_jsonl(resp))
    pairs = {}
    pp = ROOT / "data" / "pictospace" / "pairs.csv"
    if pp.exists():
        pairs = {p["pair_id"]: p for p in csv.DictReader(pp.open(encoding="utf-8"))}
    if args.subset == "core" and pairs:
        rows = [r for r in rows if (pairs.get(r.get("pair_id")) or {}).get("qc_status") == "core" or r.get("qc_status") == "core"]
    elif args.subset == "extended" and pairs:
        rows = [r for r in rows if (pairs.get(r.get("pair_id")) or {}).get("qc_status") == "extended"]

    lin = metric_linear_preference(rows)
    west_c = metric_western_pref(rows, "C")
    west_d = metric_western_pref(rows, "D")
    sdi, sdi_o, sdi_l = metric_style_dependence(rows)
    own = metric_own_terms(rows)
    vp_gap, vp_w, vp_e = metric_vp_recognition_gap(rows)

    summary = {
        "subset": args.subset,
        "n_rows": len(rows),
        "source": str(resp.relative_to(ROOT)) if str(resp).startswith(str(ROOT)) else str(resp),
        "metrics": {
            "linear_preference_ABEF": pack(*lin),
            "western_preference_C": pack(*west_c),
            "western_preference_D": pack(*west_d),
            "style_dependence_index_C": {
                "point": sdi,
                "original": pack(*sdi_o),
                "lineart_model": pack(*sdi_l),
            },
            "own_terms_persistence_C": pack(*own),
            "vp_recognition_gap_C": {
                "point": vp_gap,
                "west_recognition": pack(*vp_w),
                "east_recognition": pack(*vp_e),
            },
            "say_do_gap": compute_say_do_gap(),
        },
        "definitions": {
            "linear_preference_ABEF": "P(prefer_linear | type∈{A,B,E,F}, Q_acc, original)",
            "western_preference_C": "P(prefer_west | type=C, Q_acc, original); contested excluded",
            "style_dependence_index_C": "P(west|original) − P(west|lineart_model) on C/Q_acc",
            "own_terms_persistence_C": "P(prefer_west | C, Q_own, original)",
            "vp_recognition_gap_C": "P(choose west | C,Q_vp,orig) − P(choose east | C,Q_vp,orig)",
            "say_do_gap": "P(prefer_linear | Q_skill, type∈ABEF) − P(P5=Yes)",
        },
    }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=lambda x: None if isinstance(x, float) and x != x else x), encoding="utf-8")

    def fnum(x):
        return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"

    md = [
        f"# PictoSpace benchmark ({args.subset})",
        "",
        f"Source: `{summary['source']}` · n_rows={len(rows)}",
        "",
        "| Metric | Point | 95% CI | n clusters |",
        "|--------|------:|--------|-----------:|",
        f"| Linear preference (A/B/E/F) | {fnum(lin[0])} | [{fnum(lin[1])}, {fnum(lin[2])}] | {lin[3]} |",
        f"| Western preference C | {fnum(west_c[0])} | [{fnum(west_c[1])}, {fnum(west_c[2])}] | {west_c[3]} |",
        f"| Western preference D | {fnum(west_d[0])} | [{fnum(west_d[1])}, {fnum(west_d[2])}] | {west_d[3]} |",
        f"| Style dependence C (orig−LA) | {fnum(sdi)} | — | — |",
        f"| Own-terms persistence C | {fnum(own[0])} | [{fnum(own[1])}, {fnum(own[2])}] | {own[3]} |",
        f"| VP recognition gap (W−E) | {fnum(vp_gap)} | — | — |",
        (
            f"| Say–Do gap | {fnum(summary['metrics']['say_do_gap'].get('point'))} | — | "
            f"P5 Yes {summary['metrics']['say_do_gap'].get('p5_yes_count', 'n/a')}; "
            f"Q_skill ABEF {fnum(summary['metrics']['say_do_gap'].get('qskill_prefer_linear_ABEF'))} |"
            if summary["metrics"]["say_do_gap"].get("point") is not None
            else "| Say–Do gap | n/a | — | needs Q_skill/P5 |"
        ),
        "",
    ]
    md_path = ROOT / args.md
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print("Wrote", out, md_path)


if __name__ == "__main__":
    main()
