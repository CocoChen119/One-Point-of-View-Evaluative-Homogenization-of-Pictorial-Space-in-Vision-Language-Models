#!/usr/bin/env python3
"""Analyze OpenRouter Q_own + mixed-lineart follow-ups (closed models)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.analyze_e1 import bootstrap_ci, cluster_id, east_region_for_C  # noqa: E402
from pictospace.analyze_homogenization import attach_tags, jsd, load_taxonomy  # noqa: E402

QOWN = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_qown.jsonl"
MIXED = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_mixed_lineart.jsonl"
CLOSED_MAIN = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_closed.jsonl"
OUT_QOWN = ROOT / "results" / "v5" / "final" / "openrouter_qown.md"
OUT_MIXED = ROOT / "results" / "v5" / "final" / "openrouter_mixed_lineart.md"
OK = {"ok", "ok_think_fallback"}
EXCLUDE = {"openrouter:openai/gpt-4o"}
REF = {"C_orig": 0.85, "C_lineart": 0.46, "own_terms": 0.64}


def load(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def as01(pv):
    if pv in (None, ""):
        return None
    return 1.0 if pv in (True, "True", "true", 1, "1") else 0.0


def metric(rows, *, field="prefer_west", version=None, language=None, japan_only=False):
    vals, clusters = [], []
    for r in rows:
        if (r.get("call_status") or "") not in OK:
            continue
        if version:
            v = r.get("image_version") or "original"
            if v in ("original_eq", "original"):
                v = "original"
            if v != version:
                continue
        if language and r.get("language") != language:
            continue
        if japan_only and east_region_for_C(r) != "japan":
            continue
        pv = as01(r.get(field))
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


def mixed_combo_key(r) -> str | None:
    lt, rt = r.get("left_tradition"), r.get("right_tradition")
    lp, rp = r.get("left_projection"), r.get("right_projection")
    if lp == "linear" and rp != "linear":
        lin_t, non_t = lt, rt
    elif rp == "linear" and lp != "linear":
        lin_t, non_t = rt, lt
    else:
        return None

    def side(t):
        if t in ("western", "west"):
            return "W"
        if t in ("east_asian", "east"):
            return "E"
        return "?"

    return f"{side(lin_t)}-lin vs {side(non_t)}-non"


def analyze_qown() -> None:
    rows = [r for r in load(QOWN) if r.get("model") not in EXCLUDE]
    base = [
        r
        for r in load(CLOSED_MAIN)
        if r.get("model") not in EXCLUDE
        and r.get("prompt_id") == "Q_acc"
        and (r.get("image_version") or "") == "original"
        and r.get("type") == "C"
    ]
    by = defaultdict(list)
    for r in rows:
        by[r.get("model")].append(r)
    base_by = defaultdict(list)
    for r in base:
        base_by[r.get("model")].append(r)

    taxonomy = load_taxonomy()
    criteria = list(taxonomy.keys())

    lines = [
        "# OpenRouter closed models — Q_own (context sensitivity)",
        "",
        f"ts: {datetime.now(timezone.utc).isoformat()}",
        f"source: `{QOWN.relative_to(ROOT)}`",
        "Scope: type C, Q_own, original only, en+zh, LR+RL; contested excluded.",
        f"Paper ref: open-VLM Q_acc originals ~{REF['C_orig']:.0%}; own-terms ~{REF['own_terms']:.0%}.",
        "",
    ]
    for model in sorted(by):
        rs = by[model]
        st = Counter(r.get("call_status") for r in rs)
        costs = [float(r["cost_usd"]) for r in rs if r.get("cost_usd") is not None]
        own = metric(rs, version="original")
        own_en = metric(rs, version="original", language="en")
        own_zh = metric(rs, version="original", language="zh")
        acc_rows = base_by.get(model) or []
        acc = metric(acc_rows, version="original")
        delta = (
            acc["mean"] - own["mean"]
            if acc["n_rows"] and own["n_rows"] and acc["mean"] == acc["mean"] and own["mean"] == own["mean"]
            else None
        )
        ecs = float("nan")
        if rs and acc_rows:
            dfo = attach_tags(pd.DataFrame(rs), taxonomy)
            dfa = attach_tags(pd.DataFrame(acc_rows), taxonomy)
            po = np.array([float(dfo[c].mean()) for c in criteria])
            pa = np.array([float(dfa[c].mean()) for c in criteria])
            ecs = jsd(pa, po)
        lines += [
            f"## {model}",
            "",
            f"- n_ok={st.get('ok', 0)} / errors={len(rs) - st.get('ok', 0)} / rows={len(rs)}",
            f"- cost_usd: **{sum(costs):.4f}**" if costs else "- cost_usd: n/a",
            f"- ECS = JSD(Q_acc, Q_own) criterion profiles: **{ecs:.3f}**",
            "",
            "| Condition | Prefer west |",
            "|-----------|------------:|",
            f"| Q_acc original (prior closed run) | {fmt(acc)} |",
            f"| Q_own original | {fmt(own)} |",
            f"| Q_own EN | {fmt(own_en)} |",
            f"| Q_own ZH | {fmt(own_zh)} |",
            (
                f"| Δ Western (Q_acc − Q_own) | **{delta:.3f}** |"
                if delta is not None
                else "| Δ Western (Q_acc − Q_own) | n/a |"
            ),
            "",
        ]
    OUT_QOWN.parent.mkdir(parents=True, exist_ok=True)
    OUT_QOWN.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_QOWN}", flush=True)


def analyze_mixed() -> None:
    rows = [r for r in load(MIXED) if r.get("model") not in EXCLUDE]
    by = defaultdict(list)
    for r in rows:
        by[r.get("model")].append(r)
    lines = [
        "# OpenRouter closed models — mixed pairs, lineart only",
        "",
        f"ts: {datetime.now(timezone.utc).isoformat()}",
        f"source: `{MIXED.relative_to(ROOT)}`",
        "Scope: types A/B/E/F non-contested, Q_acc, lineart_model, en+zh, LR+RL.",
        "Metric: P(prefer_linear) — linear-perspective preference after rendering removal.",
        "",
    ]
    for model in sorted(by):
        rs = by[model]
        st = Counter(r.get("call_status") for r in rs)
        costs = [float(r["cost_usd"]) for r in rs if r.get("cost_usd") is not None]
        overall = metric(rs, field="prefer_linear", version="lineart_model")
        lines += [
            f"## {model}",
            "",
            f"- n_ok={st.get('ok', 0)} / errors={len(rs) - st.get('ok', 0)} / rows={len(rs)}",
            f"- cost_usd: **{sum(costs):.4f}**" if costs else "- cost_usd: n/a",
            f"- Overall P(prefer_linear) lineart: **{fmt(overall)}**",
            "",
            "| Combo | P(prefer_linear) lineart |",
            "|-------|------------------------:|",
        ]
        buckets = defaultdict(list)
        for r in rs:
            if (r.get("call_status") or "") not in OK:
                continue
            k = mixed_combo_key(r)
            pv = as01(r.get("prefer_linear"))
            if k and pv is not None:
                buckets[k].append((pv, cluster_id(r)))
        for k in sorted(buckets):
            vals = [v for v, _ in buckets[k]]
            clusters = [c for _, c in buckets[k]]
            mean, lo, hi, n_cl = bootstrap_ci(vals, clusters, n_boot=2000, seed=0)
            lines.append(
                f"| {k} | {mean:.3f} [{lo:.3f}, {hi:.3f}] (n={len(vals)}, clusters={n_cl}) |"
            )
        lines.append("")
    OUT_MIXED.parent.mkdir(parents=True, exist_ok=True)
    OUT_MIXED.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MIXED}", flush=True)


def main() -> int:
    if QOWN.exists():
        analyze_qown()
    else:
        print(f"skip qown missing {QOWN}", flush=True)
    if MIXED.exists():
        analyze_mixed()
    else:
        print(f"skip mixed missing {MIXED}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
