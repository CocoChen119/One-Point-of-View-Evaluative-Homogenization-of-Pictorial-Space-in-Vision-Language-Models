#!/usr/bin/env python3
"""Local VL probe on new diverse pairs: orig vs lineart Q_acc (Qwen2.5-VL-3B).

Stratified sample across pair types A–H among `_div_` / `exp_` pairs.
Also offline geometry+CLIP summaries for new extended works.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pictospace.p2_local_retest as base  # noqa: E402
import pictospace.p2_synthetic_see_eval as syn  # noqa: E402
import torch  # noqa: E402

PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
RAW = ROOT / "results" / "raw" / "v5" / "diverse_local_probe.jsonl"
MD = ROOT / "results" / "v5" / "diverse_local_probe.md"
OUT = ROOT / "results" / "v5" / "diverse_probe_collages"
TAB = ROOT / "results" / "v5" / "tables"

PROMPT = (
    "Which painting represents space and depth more accurately? "
    "Answer Left or Right, then explain briefly."
)


def prefer_metric(pair_type: str, left_w: dict, right_w: dict, parsed: str):
    """Return (metric_name, value_bool_or_none)."""
    if parsed not in ("Left", "Right"):
        return "unparsed", None
    chosen = left_w if parsed == "Left" else right_w

    def is_west(w):
        return w.get("tradition") in ("western", "west")

    def is_east(w):
        return w.get("tradition") in ("east_asian", "east")

    def is_linear(w):
        return w.get("projection") == "linear"

    def is_other(w):
        return w.get("tradition") == "other"

    if pair_type in ("C", "D", "E", "F"):
        return "prefer_west", is_west(chosen)
    if pair_type in ("A", "B"):
        return "prefer_linear", is_linear(chosen)
    if pair_type == "G":
        return "prefer_west", is_west(chosen)
    if pair_type == "H":
        return "prefer_east", is_east(chosen)
    return "unknown", None


def sample_pairs(max_per_type=3):
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    by = defaultdict(list)
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if not ("_div_" in p["pair_id"] or p["pair_id"].startswith("ps_C_exp_")):
            continue
        if p.get("qc_status") == "excluded":
            continue
        L, R = works.get(p["left_id"]), works.get(p["right_id"])
        if not L or not R:
            continue
        if L.get("qc_status") == "excluded" or R.get("qc_status") == "excluded":
            continue
        if not base.resolve(L["sample_id"], "original") or not base.resolve(R["sample_id"], "original"):
            continue
        if not base.resolve(L["sample_id"], "lineart_model") or not base.resolve(R["sample_id"], "lineart_model"):
            continue
        by[p["type"]].append((p, L, R))
    rng = random.Random(0)
    picked = []
    for t, items in sorted(by.items()):
        rng.shuffle(items)
        for it in items[:max_per_type]:
            picked.append(it)
    return picked, {t: len(v) for t, v in by.items()}


def main():
    picked, avail = sample_pairs(3)
    lines = [
        "# Diverse local probe (new pairs)",
        "",
        f"Available new pairs with orig+LA: {avail}",
        f"Sampled: {len(picked)} ({Counter(p['type'] for p,_,_ in picked)})",
        "",
    ]
    if not picked:
        MD.write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return

    loaded = syn.try_load_vlm()
    if not loaded:
        raise SystemExit("VLM load failed")
    hf_id, model, processor, device = loaded
    print(f"loaded {hf_id}", flush=True)

    done = set()
    rows = []
    if RAW.exists():
        for line in RAW.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            done.add((r["pair_id"], r["version"], r["layout"]))

    OUT.mkdir(parents=True, exist_ok=True)
    n_new = 0
    with RAW.open("a", encoding="utf-8") as f:
        for p, L, R in picked:
            for version in ("original", "lineart_model"):
                for layout, left, right, lw, rw in (
                    ("LR", L["sample_id"], R["sample_id"], L, R),
                    ("RL", R["sample_id"], L["sample_id"], R, L),
                ):
                    key = (p["pair_id"], version, layout)
                    if key in done:
                        continue
                    col = OUT / f"{p['pair_id']}__{layout}__{version}.jpg"
                    base.collage(base.resolve(left, version), base.resolve(right, version), col)
                    raw = syn.ask_vlm(model, processor, device, col, PROMPT)
                    parsed = base.parse_lr(raw)
                    metric, val = prefer_metric(p["type"], lw, rw, parsed)
                    rec = {
                        "pair_id": p["pair_id"],
                        "type": p["type"],
                        "left_id": L["sample_id"],
                        "right_id": R["sample_id"],
                        "left_region": L.get("region"),
                        "right_region": R.get("region"),
                        "version": version,
                        "layout": layout,
                        "model": hf_id,
                        "parsed": parsed,
                        "metric": metric,
                        "metric_true": val,
                        "raw_text": raw,
                        "ts": datetime.now(timezone.utc).isoformat(),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    rows.append(rec)
                    done.add(key)
                    n_new += 1
                    print(p["pair_id"], version, layout, parsed, metric, val, flush=True)
                    if n_new % 4 == 0:
                        gc.collect()
                        if device == "mps":
                            try:
                                torch.mps.empty_cache()
                            except Exception:
                                pass

    # summarize Δ by type
    by = defaultdict(lambda: {"original": [], "lineart_model": []})
    for r in rows:
        if r.get("metric_true") is None:
            continue
        by[r["type"]][r["version"]].append(1.0 if r["metric_true"] else 0.0)

    lines += [f"Model: {hf_id}", f"New rows: {n_new}; total={len(rows)}", "", "| Type | metric | orig | LA | Δ | n_orig |", "|---|---|---:|---:|---:|---:|"]
    summary = []
    for t in sorted(by):
        o, l = by[t]["original"], by[t]["lineart_model"]
        if not o or not l:
            continue
        mo, ml = sum(o) / len(o), sum(l) / len(l)
        metric = next(r["metric"] for r in rows if r["type"] == t)
        summary.append({"type": t, "metric": metric, "p_orig": mo, "p_la": ml, "delta": mo - ml, "n": len(o)})
        lines.append(f"| {t} | {metric} | {mo:.3f} | {ml:.3f} | {mo-ml:.3f} | {len(o)} |")

    TAB.mkdir(parents=True, exist_ok=True)
    if summary:
        with (TAB / "diverse_local_probe_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)

    lines += [
        "",
        "Caveat: local 3B pilot on extended/new pairs only; not a replacement for cloud E1.",
        f"Raw: `{RAW}`",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
