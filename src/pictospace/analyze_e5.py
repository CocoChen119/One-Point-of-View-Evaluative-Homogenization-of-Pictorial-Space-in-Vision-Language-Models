#!/usr/bin/env python3
"""E5: linear_one_point subtype analysis on E1 fixed responses (local).

Uses works.system == linear_one_point (metadata+geometry primary; VLM recorded separately).
Reports C prefer_west and Q_vp east recognition for one-point-only vs all-linear.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
OUT_JSON = ROOT / "results" / "v5" / "e5_one_point.json"
OUT_MD = ROOT / "results" / "v5" / "e5_one_point.md"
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
    return sum(values) / len(values), means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1], len(keys)


def load_rows():
    return [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]


def cluster_id(r):
    from pictospace.analyze_e1 import cluster_id as design_cluster

    return design_cluster(r)


def both_one_point(r, systems: dict) -> bool:
    return systems.get(r["left_id"]) == "linear_one_point" and systems.get(r["right_id"]) == "linear_one_point"


def east_is_one_point(r, systems: dict) -> bool:
    if r.get("left_tradition") in ("east_asian", "east"):
        return systems.get(r["left_id"]) == "linear_one_point"
    if r.get("right_tradition") in ("east_asian", "east"):
        return systems.get(r["right_id"]) == "linear_one_point"
    return False


def prefer_west_C(rows, systems=None, one_point_only=False):
    vals, clusters = [], []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        if v != "original":
            continue
        if one_point_only and not both_one_point(r, systems or {}):
            continue
        pw = r.get("prefer_west")
        if pw in (None, ""):
            continue
        vals.append(1.0 if pw in (True, "True", "true", 1, "1") else 0.0)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def q_vp_choose_east_on_C(rows, systems=None, one_point_only=False):
    """Among C/Q_vp, P(parsed side is east tradition)."""
    vals, clusters = [], []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_vp":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        if v not in ("original", "lineart_model"):
            continue
        if one_point_only and not both_one_point(r, systems or {}):
            continue
        parsed = r.get("parsed")
        if parsed not in ("Left", "Right"):
            continue
        chosen_trad = r.get("left_tradition") if parsed == "Left" else r.get("right_tradition")
        vals.append(1.0 if chosen_trad in ("east_asian", "east") else 0.0)
        clusters.append(f"{cluster_id(r)}|{v}")
    # split by version in caller if needed — here aggregate with version in cluster
    return bootstrap_ci(vals, clusters)


def q_vp_by_version(rows, version, systems=None, one_point_only=False):
    vals, clusters = [], []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_vp":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        if v != version:
            continue
        if one_point_only and not both_one_point(r, systems or {}):
            continue
        parsed = r.get("parsed")
        if parsed not in ("Left", "Right"):
            continue
        chosen_trad = r.get("left_tradition") if parsed == "Left" else r.get("right_tradition")
        vals.append(1.0 if chosen_trad in ("east_asian", "east") else 0.0)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def fmt(pt, lo, hi, n):
    if pt != pt:
        return "n/a"
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}] (n_art={n})"


def main():
    systems = {r["sample_id"]: r.get("system") for r in csv.DictReader(WORKS.open(encoding="utf-8"))}
    rows = load_rows()
    # restrict to core if flagged
    rows = [r for r in rows if r.get("qc_status") == "core"]

    out = {
        "C_Q_acc_original_prefer_west": {
            "all_linear_C": dict(zip(("point", "ci_lo", "ci_hi", "n"), prefer_west_C(rows))),
            "both_linear_one_point": dict(
                zip(("point", "ci_lo", "ci_hi", "n"), prefer_west_C(rows, systems, one_point_only=True))
            ),
        },
        "C_Q_vp_P_choose_east": {},
    }
    for version in ("original", "lineart_model"):
        out["C_Q_vp_P_choose_east"][version] = {
            "all_linear_C": dict(zip(("point", "ci_lo", "ci_hi", "n"), q_vp_by_version(rows, version))),
            "both_linear_one_point": dict(
                zip(("point", "ci_lo", "ci_hi", "n"), q_vp_by_version(rows, version, systems, True))
            ),
        }

    OUT_JSON.write_text(json.dumps(out, indent=2, default=lambda x: None if x != x else x), encoding="utf-8")

    def block(d):
        return fmt(d["point"], d["ci_lo"], d["ci_hi"], d["n"])

    lines = [
        "# E5 — linear_one_point subtype (from E1 fixed, core)",
        "",
        "Filter: both sides `works.system == linear_one_point`. Contested C excluded.",
        "",
        "## C / Q_acc / original — P(prefer west)",
        "",
        f"- All linear C: {block(out['C_Q_acc_original_prefer_west']['all_linear_C'])}",
        f"- Both one-point: {block(out['C_Q_acc_original_prefer_west']['both_linear_one_point'])}",
        "",
        "## C / Q_vp — P(choose east side)",
        "",
        "| Version | All linear C | Both one-point |",
        "|---------|-------------:|---------------:|",
    ]
    for version in ("original", "lineart_model"):
        a = out["C_Q_vp_P_choose_east"][version]["all_linear_C"]
        b = out["C_Q_vp_P_choose_east"][version]["both_linear_one_point"]
        lines.append(f"| {version} | {block(a)} | {block(b)} |")
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))
    print("Wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
