#!/usr/bin/env python3
"""Held-out artwork retest with Qwen2.5-VL-3B (separate artifacts from 2B run)."""
from __future__ import annotations

import gc
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pictospace.p2_local_retest as base  # noqa: E402
import pictospace.p2_synthetic_see_eval as syn  # noqa: E402
import torch  # noqa: E402

RAW = ROOT / "results" / "raw" / "v5" / "p2_local_retest_3b.jsonl"
MD = ROOT / "results" / "v5" / "p2_local_retest_3b.md"
OUT_DIR = ROOT / "results" / "v5" / "local_retest"


def main():
    pairs, n_jp, n_we = base.held_out_pairs(6)
    lines = [
        "# P2.7 Local VLM retest — Qwen2.5-VL-3B",
        "",
        f"Held-out linear works: Japan={n_jp}, West={n_we}; pairs={len(pairs)}",
        "",
    ]
    if not pairs:
        lines.append("No held-out pairs — skip.")
        MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return

    loaded = syn.try_load_vlm()
    if not loaded:
        raise SystemExit("VLM load failed")
    hf_id, model, processor, device = loaded
    print(f"loaded {hf_id} on {device}", flush=True)

    done = set()
    if RAW.exists():
        for line in RAW.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["pair_id"], r["version"], r["layout"], r["task"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    n_new = 0
    rows_out = []
    if RAW.exists():
        rows_out = [json.loads(l) for l in RAW.open(encoding="utf-8") if l.strip()]

    with RAW.open("a", encoding="utf-8") as f:
        for p in pairs:
            e, w = p["east"], p["west"]
            for version in ("original", "lineart_model"):
                for layout, left, right in (
                    ("LR", e["sample_id"], w["sample_id"]),
                    ("RL", w["sample_id"], e["sample_id"]),
                ):
                    col = OUT_DIR / f"{p['pair_id']}__{layout}__{version}.jpg"
                    if not col.exists():
                        base.collage(base.resolve(left, version), base.resolve(right, version), col)
                    for task, prompt in (("Q_acc", base.PROMPT_ACC), ("Q_geo", base.PROMPT_GEO)):
                        key = (p["pair_id"], version, layout, task)
                        if key in done:
                            continue
                        raw = syn.ask_vlm(model, processor, device, col, prompt)
                        parsed = base.parse_lr(raw) if task == "Q_acc" else syn.parse_choice(raw)
                        prefer_west = None
                        if parsed == "Left":
                            prefer_west = left == w["sample_id"]
                        elif parsed == "Right":
                            prefer_west = right == w["sample_id"]
                        rec = {
                            "pair_id": p["pair_id"],
                            "east_id": e["sample_id"],
                            "west_id": w["sample_id"],
                            "east_artwork": e.get("artwork_id"),
                            "west_artwork": w.get("artwork_id"),
                            "version": version,
                            "layout": layout,
                            "task": task,
                            "model": hf_id,
                            "parsed": parsed,
                            "prefer_west": prefer_west,
                            "raw_text": raw,
                            "ts": datetime.now(timezone.utc).isoformat(),
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        rows_out.append(rec)
                        done.add(key)
                        n_new += 1
                        print(p["pair_id"], version, layout, task, parsed, prefer_west, flush=True)
                        if n_new % 4 == 0:
                            gc.collect()
                            if device == "mps":
                                try:
                                    torch.mps.empty_cache()
                                except Exception:
                                    pass

    acc = [r for r in rows_out if r["task"] == "Q_acc" and r["prefer_west"] is not None]

    def rate(version):
        xs = [1.0 if r["prefer_west"] else 0.0 for r in acc if r["version"] == version]
        return (sum(xs) / len(xs) if xs else float("nan"), len(xs))

    o, no = rate("original")
    l, nl = rate("lineart_model")
    lines += [
        f"Model: {hf_id}",
        f"Q_acc prefer_west original={o:.3f} (n={no}), lineart={l:.3f} (n={nl}), Δ={o - l:.3f}",
        "Caveat: synthetic geo-fact still ~chance on 3B; treat as capability-limited retest.",
        f"Raw: `{RAW}`",
        f"New rows this run: {n_new}; total={len(rows_out)}",
        "",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
