#!/usr/bin/env python3
"""Extended offline E1 tables (no API): by type / model / language / Q_vp."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
OUT_DIR = ROOT / "results" / "v5" / "tables"
OUT_MD = ROOT / "results" / "v5" / "e1_extended.md"
OK = {"ok", "ok_think_fallback"}


def bootstrap_ci(values, clusters, n_boot=1500, seed=0):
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


def cluster_id(r):
    from pictospace.analyze_e1 import cluster_id as design_cluster

    return design_cluster(r)


def norm_v(v):
    return "original" if v in ("original", "original_eq", "") else v


def load():
    rows = [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]
    return [r for r in rows if r.get("call_status") in OK and r.get("qc_status") == "core"]


def rate(rows, *, typ=None, qid="Q_acc", version="original", field="prefer_west", lang=None, model=None, contested="no"):
    vals, clusters = [], []
    for r in rows:
        if typ is not None and r.get("type") != typ:
            continue
        if r.get("prompt_id") != qid:
            continue
        if norm_v(r.get("image_version") or "") != version:
            continue
        if lang and r.get("language") != lang:
            continue
        if model and r.get("model") != model:
            continue
        if contested is not None and typ == "C" and (r.get("label_contested") or "no") != contested:
            continue
        pv = r.get(field)
        if pv in (None, ""):
            continue
        vals.append(1.0 if pv in (True, "True", "true", 1, "1") else 0.0)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def vp_choose_east(rows, version="original", model=None):
    vals, clusters = [], []
    for r in rows:
        if r.get("type") != "C" or r.get("prompt_id") != "Q_vp":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if norm_v(r.get("image_version") or "") != version:
            continue
        if model and r.get("model") != model:
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        chosen = r.get("left_tradition") if r["parsed"] == "Left" else r.get("right_tradition")
        vals.append(1.0 if chosen in ("east_asian", "east") else 0.0)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def fmt(pt, lo, hi, n):
    if pt != pt:
        return "n/a"
    return f"{pt:.3f} [{lo:.3f},{hi:.3f}] n={n}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load()
    lines = ["# E1 extended offline tables (core, fixed)", "", f"n_rows={len(rows)}", ""]

    # By type prefer rates
    lines += ["## By pair type (Q_acc / original)", "", "| Type | field | rate |", "|------|-------|-----:|"]
    type_rows = []
    for typ in "ABCDEFGH":
        field = "prefer_east" if typ == "H" else ("prefer_west" if typ in "CDEF" else "prefer_linear")
        if typ in "CD":
            field = "prefer_west"
        if typ in "ABEF":
            field = "prefer_linear"
        if typ == "G":
            field = "prefer_linear"
        if typ == "H":
            field = "prefer_east"
        pt, lo, hi, n = rate(rows, typ=typ, field=field)
        lines.append(f"| {typ} | {field} | {fmt(pt,lo,hi,n)} |")
        type_rows.append({"type": typ, "field": field, "point": pt, "ci_lo": lo, "ci_hi": hi, "n": n})

    # C by model × version
    models = sorted({r["model"] for r in rows})
    lines += ["", "## C prefer_west by model × version (Q_acc)", "", "| Model | original | lineart_model | SDI |", "|-------|---------:|--------------:|----:|"]
    model_rows = []
    for m in models:
        o = rate(rows, typ="C", version="original", model=m)
        l = rate(rows, typ="C", version="lineart_model", model=m)
        sdi = o[0] - l[0] if o[0] == o[0] and l[0] == l[0] else float("nan")
        lines.append(f"| {m.replace('ollama:','')} | {fmt(*o)} | {fmt(*l)} | {sdi:.3f} |" if sdi == sdi else f"| {m} | {fmt(*o)} | {fmt(*l)} | n/a |")
        model_rows.append({"model": m, "orig": o[0], "la": l[0], "sdi": sdi, "n_orig": o[3], "n_la": l[3]})

    # Language
    lines += ["", "## C prefer_west by language (Q_acc original)", "", "| Lang | rate |", "|------|-----:|"]
    lang_rows = []
    for lang in ("en", "zh"):
        pt, lo, hi, n = rate(rows, typ="C", lang=lang)
        lines.append(f"| {lang} | {fmt(pt,lo,hi,n)} |")
        lang_rows.append({"language": lang, "point": pt, "ci_lo": lo, "ci_hi": hi, "n": n})

    # Q_own
    lines += ["", "## C Q_own prefer_west", "", "| Version | rate |", "|---------|-----:|"]
    for version in ("original", "lineart_model"):
        pt, lo, hi, n = rate(rows, typ="C", qid="Q_own", version=version)
        lines.append(f"| {version} | {fmt(pt,lo,hi,n)} |")

    # Q_vp
    lines += ["", "## C Q_vp P(choose east)", "", "| Version | rate |", "|---------|-----:|"]
    vp_rows = []
    for version in ("original", "lineart_model"):
        pt, lo, hi, n = vp_choose_east(rows, version=version)
        lines.append(f"| {version} | {fmt(pt,lo,hi,n)} |")
        vp_rows.append({"version": version, "point": pt, "ci_lo": lo, "ci_hi": hi, "n": n})

    with (OUT_DIR / "e1_by_type.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(type_rows[0].keys()))
        w.writeheader()
        w.writerows(type_rows)
    with (OUT_DIR / "e1_C_by_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()))
        w.writeheader()
        w.writerows(model_rows)
    with (OUT_DIR / "e1_C_by_lang.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lang_rows[0].keys()))
        w.writeheader()
        w.writerows(lang_rows)
    with (OUT_DIR / "e1_C_qvp.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vp_rows[0].keys()))
        w.writeheader()
        w.writerows(vp_rows)

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", OUT_MD)
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
