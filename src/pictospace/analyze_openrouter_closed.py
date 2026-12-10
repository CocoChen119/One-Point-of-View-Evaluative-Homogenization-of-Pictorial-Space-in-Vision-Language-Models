#!/usr/bin/env python3
"""Analyze OpenRouter closed-model PictoSpace replication."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.analyze_e1 import bootstrap_ci, cluster_id, east_region_for_C  # noqa: E402

RAW = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_closed.jsonl"
OUT = ROOT / "results" / "v5" / "final" / "openrouter_closed.md"
OK = {"ok", "ok_think_fallback"}
REF = {"C_orig": 0.85, "C_lineart": 0.46, "japan_orig": 0.89, "japan_lineart": 0.40}
# Partial GPT-4o rows kept for provenance but excluded from main tables.
EXCLUDE_MAIN = {"openrouter:openai/gpt-4o"}


def as_bool01(pv):
    if pv in (None, ""):
        return None
    return 1.0 if pv in (True, "True", "true", 1, "1") else 0.0


def metric(rows, *, version="original", language=None, japan_only=False):
    vals, clusters = [], []
    for r in rows:
        if (r.get("call_status") or "") not in OK:
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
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
        if japan_only and east_region_for_C(r) != "japan":
            continue
        pv = as_bool01(r.get("prefer_west"))
        if pv is None:
            continue
        vals.append(pv)
        clusters.append(cluster_id(r))
    mean, lo, hi, n_cl = bootstrap_ci(vals, clusters, n_boot=2000, seed=0)
    return {"mean": mean, "ci95": [lo, hi], "n_rows": len(vals), "n_clusters": n_cl}


def fmt(m):
    if not m or m["n_rows"] == 0:
        return "n/a"
    return f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] (n={m['n_rows']})"


def rate(rows, *, version, language=None):
    m = metric(rows, version=version, language=language)
    return m


def main() -> int:
    rows = [json.loads(l) for l in RAW.open(encoding="utf-8") if l.strip()] if RAW.exists() else []
    by_model = defaultdict(list)
    for r in rows:
        by_model[r.get("model") or "?"].append(r)

    lines = [
        "# OpenRouter closed models — PictoSpace core replication",
        "",
        f"ts_report: {datetime.now(timezone.utc).isoformat()}",
        f"source: `{RAW.relative_to(ROOT)}`",
        "Main models: `openai/gpt-6.2-astra`, `google/gemini-3.5-flash`, `anthropic/claude-sonnet-5.5`",
        "Scope: type C, Q_acc, original+lineart_model, en+zh, LR+RL; contested excluded.",
        "95% CI: design-cluster bootstrap n_boot=2000 seed=0.",
        "Paper ref (6 open VLMs pooled): originals **85%**, line drawings **46%** Western preference.",
        "",
    ]

    # Partial GPT-4o note
    if "openrouter:openai/gpt-4o" in by_model:
        rs = by_model["openrouter:openai/gpt-4o"]
        st = Counter(r.get("call_status") for r in rs)
        lines += [
            "## GPT-4o (partial, not used)",
            "",
            f"- Kept for provenance only; **excluded from main results**.",
            f"- rows={len(rs)} call_status={dict(st)}",
            "",
        ]

    main_models = [m for m in sorted(by_model) if m not in EXCLUDE_MAIN]
    for model in main_models:
        rs = by_model[model]
        st = Counter(r.get("call_status") for r in rs)
        n_ok = st.get("ok", 0) + st.get("ok_think_fallback", 0)
        n_err = len(rs) - n_ok
        ts = [r.get("ts") for r in rs if r.get("ts")]
        costs = [float(r["cost_usd"]) for r in rs if r.get("cost_usd") is not None]
        total_cost = sum(costs) if costs else float("nan")

        c_o = rate(rs, version="original")
        c_l = rate(rs, version="lineart_model")
        en_o = rate(rs, version="original", language="en")
        zh_o = rate(rs, version="original", language="zh")
        en_l = rate(rs, version="lineart_model", language="en")
        zh_l = rate(rs, version="lineart_model", language="zh")
        jp_o = metric(rs, version="original", japan_only=True)
        jp_l = metric(rs, version="lineart_model", japan_only=True)
        delta = None
        if c_o["n_rows"] and c_l["n_rows"] and c_o["mean"] == c_o["mean"] and c_l["mean"] == c_l["mean"]:
            delta = c_o["mean"] - c_l["mean"]

        # request params summary
        params = Counter(json.dumps(r.get("request_params") or {}, sort_keys=True) for r in rs if r.get("call_status") == "ok")

        lines += [
            f"## {model}",
            "",
            f"- n_ok={n_ok} / n_error={n_err} (rows={len(rs)}; status={dict(st)})",
            f"- date_range: {min(ts) if ts else ''} → {max(ts) if ts else ''}",
            f"- total_cost_usd: **{total_cost:.4f}** (from {len(costs)} rows with usage.cost)",
            f"- request_params modes: {len(params)} unique; most common: `{params.most_common(1)[0][0] if params else 'n/a'}`",
            "",
            "| Condition | This model | Paper ref |",
            "|-----------|----------:|----------:|",
            f"| C original (all lang) | {fmt(c_o)} | {REF['C_orig']:.0%} |",
            f"| C lineart (all lang) | {fmt(c_l)} | {REF['C_lineart']:.0%} |",
            f"| Original EN | {fmt(en_o)} | — |",
            f"| Original ZH | {fmt(zh_o)} | — |",
            f"| Lineart EN | {fmt(en_l)} | — |",
            f"| Lineart ZH | {fmt(zh_l)} | — |",
            f"| Japan orig | {fmt(jp_o)} | {REF['japan_orig']:.0%} |",
            f"| Japan lineart | {fmt(jp_l)} | {REF['japan_lineart']:.0%} |",
            (
                f"| Δ Western (orig−lineart) | **{delta:.3f}** | — |"
                if delta is not None
                else "| Δ Western (orig−lineart) | n/a | — |"
            ),
            "",
        ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} main_models={main_models} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
