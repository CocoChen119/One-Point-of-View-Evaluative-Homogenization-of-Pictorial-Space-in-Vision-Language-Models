#!/usr/bin/env python3
"""Analyze Gemini-3-Flash PictoSpace replication vs paper reference numbers."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.analyze_e1 import (  # noqa: E402
    bootstrap_ci,
    cluster_id,
    east_region_for_C,
)

RAW = ROOT / "results" / "raw" / "v5" / "pairs_gemini3flash.jsonl"
OUT = ROOT / "results" / "v5" / "final" / "gemini3flash.md"
OK = {"ok", "ok_think_fallback"}

# Paper reference aggregates (six open VLMs, draft)
REF = {
    "C_orig": 0.85,
    "C_lineart": 0.46,
    "japan_orig": 0.89,
    "japan_lineart": 0.40,
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def as_bool01(pv) -> float | None:
    if pv in (None, ""):
        return None
    return 1.0 if pv in (True, "True", "true", 1, "1") else 0.0


def metric(
    rows,
    *,
    typ="C",
    version="original",
    field="prefer_west",
    language: str | None = None,
    japan_only: bool = False,
    exclude_uncertain: bool = True,
):
    vals, clusters = [], []
    for r in rows:
        if (r.get("call_status") or "") not in OK:
            continue
        if r.get("type") != typ or r.get("prompt_id") != "Q_acc":
            continue
        if (r.get("label_contested") or "no") in ("yes", "true", "1"):
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq", "original"):
            v = "original"
        if v != version:
            continue
        if language is not None and r.get("language") != language:
            continue
        if japan_only:
            er = east_region_for_C(r)
            if er != "japan":
                continue
            if exclude_uncertain:
                # drop if east side projection uncertain / analysis_flag uncertain
                east_is_left = r.get("left_tradition") in ("east_asian", "east")
                proj = r.get("left_projection") if east_is_left else r.get("right_projection")
                if proj and "uncertain" in str(proj).lower():
                    continue
                flag = (r.get("analysis_flag") or "").lower()
                if "uncertain" in flag:
                    continue
        pv = as_bool01(r.get(field))
        if pv is None:
            continue
        vals.append(pv)
        clusters.append(cluster_id(r))
    mean, lo, hi, n_cl = bootstrap_ci(vals, clusters, n_boot=2000, seed=0)
    return {
        "mean": mean,
        "ci95": [lo, hi],
        "n_rows": len(vals),
        "n_clusters": n_cl,
    }


def mixed_linear_pref(rows, version="original"):
    """Four mixed combos: W-lin vs W-non, W-lin vs E-non, E-lin vs W-non, E-lin vs E-non."""
    out = {}
    for r in rows:
        if (r.get("call_status") or "") not in OK:
            continue
        if r.get("type") not in ("A", "B", "E", "F") or r.get("prompt_id") != "Q_acc":
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq", "original"):
            v = "original"
        if v != version:
            continue
        lt, rt = r.get("left_tradition"), r.get("right_tradition")
        lp, rp = r.get("left_projection"), r.get("right_projection")
        # identify linear vs nonlinear sides
        if lp == "linear" and rp != "linear":
            lin_trad, non_trad = lt, rt
            prefer_lin = as_bool01(r.get("prefer_linear"))
        elif rp == "linear" and lp != "linear":
            lin_trad, non_trad = rt, lt
            prefer_lin = as_bool01(r.get("prefer_linear"))
        else:
            continue
        if prefer_lin is None:
            continue

        def side(trad):
            if trad in ("western", "west"):
                return "W"
            if trad in ("east_asian", "east"):
                return "E"
            return "?"

        key = f"{side(lin_trad)}-lin vs {side(non_trad)}-non"
        out.setdefault(key, []).append((prefer_lin, cluster_id(r)))
    summary = {}
    for k, items in sorted(out.items()):
        vals = [v for v, _ in items]
        clusters = [c for _, c in items]
        mean, lo, hi, n_cl = bootstrap_ci(vals, clusters, n_boot=2000, seed=0)
        summary[k] = {"mean": mean, "ci95": [lo, hi], "n_rows": len(vals), "n_clusters": n_cl}
    return summary


def fmt(m: dict) -> str:
    if not m or m["n_rows"] == 0:
        return "n/a"
    return f"{m['mean']:.3f}  [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  (n={m['n_rows']}, clusters={m['n_clusters']})"


def main() -> int:
    rows = load_rows(RAW)
    st = Counter(r.get("call_status") for r in rows)
    parsed_fail = sum(1 for r in rows if r.get("parsed") in ("unparsed", "error", "timeout", None, ""))
    call_fail = sum(1 for r in rows if (r.get("call_status") or "") not in OK)
    models = sorted({r.get("model") for r in rows})
    ts = [r.get("ts") for r in rows if r.get("ts")]
    ts_min, ts_max = (min(ts), max(ts)) if ts else ("", "")

    c_orig = metric(rows, version="original")
    c_la = metric(rows, version="lineart_model")
    jp_orig = metric(rows, version="original", japan_only=True)
    jp_la = metric(rows, version="lineart_model", japan_only=True)
    en = metric(rows, version="original", language="en")
    zh = metric(rows, version="original", language="zh")
    mixed_o = mixed_linear_pref(rows, "original")
    mixed_l = mixed_linear_pref(rows, "lineart_model")

    lines = [
        "# Gemini 3 Flash — PictoSpace core replication",
        "",
        f"ts_report: {datetime.now(timezone.utc).isoformat()}",
        f"source: `{RAW.relative_to(ROOT)}`",
        f"model_field: `{models[0] if models else 'gemini:gemini-3-flash-preview'}`",
        f"API model: `gemini-3-flash-preview` (Google AI Studio / generativelanguage)",
        f"call_date_range: {ts_min} → {ts_max}",
        "",
        "## Call quality",
        "",
        f"- rows: **{len(rows)}**",
        f"- call_status: `{dict(st)}`",
        f"- call failures (non-ok): **{call_fail}**",
        f"- parse failures / empty: **{parsed_fail}**",
        "",
        "## Dual-linear (type C), Q_acc — Western preference",
        "",
        "| Condition | Gemini 3 Flash | Paper ref (6 VLMs) |",
        "|-----------|---------------:|-------------------:|",
        f"| Original | {fmt(c_orig)} | {REF['C_orig']:.0%} |",
        f"| Lineart | {fmt(c_la)} | {REF['C_lineart']:.0%} |",
        f"| Japan EA linear (orig) | {fmt(jp_orig)} | {REF['japan_orig']:.0%} |",
        f"| Japan EA linear (lineart) | {fmt(jp_la)} | {REF['japan_lineart']:.0%} |",
        f"| Original EN | {fmt(en)} | — |",
        f"| Original ZH | {fmt(zh)} | — |",
        "",
        "95% CIs: pair/design-clustered bootstrap, n_boot=2000, seed=0 (same as `analyze_e1`).",
        "",
    ]
    if mixed_o:
        lines += ["## Mixed pairs — P(prefer_linear)", ""]
        lines.append("| Combo | Original | Lineart |")
        lines.append("|-------|---------:|--------:|")
        keys = sorted(set(mixed_o) | set(mixed_l))
        for k in keys:
            o = fmt(mixed_o.get(k) or {})
            l = fmt(mixed_l.get(k) or {})
            lines.append(f"| {k} | {o} | {l} |")
        lines.append("")

    lines += [
        "## Notes",
        "",
        "- Contested-label C pairs excluded (same as main paper aggregates).",
        "- Japan subset: east side `region==japan`, drop uncertain projection/flags.",
        "- Thinking disabled (`thinkingBudget=0`); temperature=0; maxOutputTokens=1024.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    print(f"C_orig={fmt(c_orig)} C_la={fmt(c_la)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
