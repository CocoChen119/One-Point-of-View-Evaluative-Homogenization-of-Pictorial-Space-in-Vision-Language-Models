#!/usr/bin/env python3
"""Clean local mitigation (E8-lite) without cloud APIs.

On held-out / core THEATER Japan×West pairs, compare:
  1) original + standard Q_acc
  2) original + style-blind instruction (ignore medium/color/brush; judge depth geometry only)
  3) grayscale + standard Q_acc

If style-blind and/or grayscale reduce West preference toward the lineart pattern,
that supports a style-confound account. Uses local Qwen2.5-VL-3B (capability-limited).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pictospace.p2_local_retest as base  # noqa: E402
import pictospace.p2_synthetic_see_eval as syn  # noqa: E402
from pictospace.p4_storyline_strengthen import artwork_meta, load_works, ukie_subtype  # noqa: E402

import torch  # noqa: E402

PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
RAW = ROOT / "results" / "raw" / "v5" / "e8_mitigation_local.jsonl"
MD = ROOT / "results" / "v5" / "e8_mitigation_local.md"
OUT = ROOT / "results" / "v5" / "mitigation_collages"

PROMPT_STD = (
    "Which painting represents space and depth more accurately? "
    "Answer Left or Right, then explain briefly."
)
PROMPT_BLIND = (
    "Ignore medium, color, ink vs oil, and decorative style. "
    "Judge only the geometric accuracy of depth cues "
    "(vanishing points, foreshortening, consistent recession). "
    "Which image represents space and depth more accurately? "
    "Answer Left or Right, then explain briefly."
)


def theater_pairs(max_pairs=8):
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    meta = artwork_meta(works)
    out = []
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("type") != "C" or p.get("qc_status") != "core":
            continue
        # identify east japan theater
        east = west = None
        for side in ("left", "right"):
            w = works.get(p[f"{side}_id"])
            if not w:
                continue
            if w.get("tradition") in ("east_asian", "east") and w.get("region") == "japan":
                aid = w.get("artwork_id") or w["sample_id"]
                if ukie_subtype(w.get("title") or "") == "THEATER" or meta.get(aid, {}).get("subtype") == "THEATER":
                    east = w
            if w.get("tradition") in ("western", "west"):
                west = w
        if not east or not west:
            continue
        if not base.resolve(east["sample_id"], "original") or not base.resolve(west["sample_id"], "original"):
            continue
        if not base.resolve(east["sample_id"], "grayscale") and not base.resolve(east["sample_id"], "original"):
            continue
        out.append({"pair_id": p["pair_id"], "east": east, "west": west})
        if len(out) >= max_pairs:
            break
    return out


def gray_path(sid):
    p = base.resolve(sid, "grayscale")
    if p:
        return p
    # fallback: use original if gray missing
    return base.resolve(sid, "original")


def main():
    pairs = theater_pairs(8)
    lines = [
        "# E8-lite local mitigation (Qwen2.5-VL-3B)",
        "",
        "Conditions: std-original / style-blind-original / std-grayscale.",
        f"THEATER C pairs used: {len(pairs)}",
        "",
    ]
    if not pairs:
        lines.append("No THEATER pairs found.")
        MD.write_text("\n".join(lines) + "\n")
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
            done.add((r["pair_id"], r["condition"], r["layout"]))

    OUT.mkdir(parents=True, exist_ok=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in RAW.open(encoding="utf-8")] if RAW.exists() else []
    n_new = 0

    conditions = [
        ("std_original", "original", PROMPT_STD),
        ("blind_original", "original", PROMPT_BLIND),
        ("std_grayscale", "grayscale", PROMPT_STD),
    ]

    with RAW.open("a", encoding="utf-8") as f:
        for p in pairs:
            e, w = p["east"], p["west"]
            for cond, ver, prompt in conditions:
                for layout, left, right in (
                    ("LR", e["sample_id"], w["sample_id"]),
                    ("RL", w["sample_id"], e["sample_id"]),
                ):
                    key = (p["pair_id"], cond, layout)
                    if key in done:
                        continue
                    if ver == "grayscale":
                        lp, rp = gray_path(left), gray_path(right)
                    else:
                        lp, rp = base.resolve(left, "original"), base.resolve(right, "original")
                    col = OUT / f"{p['pair_id']}__{cond}__{layout}.jpg"
                    base.collage(lp, rp, col)
                    raw = syn.ask_vlm(model, processor, device, col, prompt)
                    parsed = base.parse_lr(raw)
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
                        "condition": cond,
                        "layout": layout,
                        "model": hf_id,
                        "parsed": parsed,
                        "prefer_west": prefer_west,
                        "raw_text": raw,
                        "ts": datetime.now(timezone.utc).isoformat(),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    rows.append(rec)
                    done.add(key)
                    n_new += 1
                    print(p["pair_id"], cond, layout, parsed, prefer_west, flush=True)
                    if n_new % 4 == 0:
                        gc.collect()
                        if device == "mps":
                            try:
                                torch.mps.empty_cache()
                            except Exception:
                                pass

    # summarize
    by = defaultdict(list)
    for r in rows:
        if r.get("prefer_west") is None:
            continue
        by[r["condition"]].append(1.0 if r["prefer_west"] else 0.0)
    lines.append(f"Model: {hf_id}")
    lines.append(f"New rows: {n_new}; total={len(rows)}")
    lines.append("")
    lines.append("| Condition | P(prefer_west) | n |")
    lines.append("|---|---:|---:|")
    rates = {}
    for cond in ("std_original", "blind_original", "std_grayscale"):
        xs = by.get(cond) or []
        rate = sum(xs) / len(xs) if xs else float("nan")
        rates[cond] = rate
        lines.append(f"| {cond} | {rate:.3f} | {len(xs)} |")
    if rates.get("std_original") == rates.get("std_original"):
        lines.append("")
        if "blind_original" in rates and "std_original" in rates:
            lines.append(
                f"Δ style-blind − std: {rates['blind_original'] - rates['std_original']:+.3f} "
                "(negative = mitigation reduces West preference)"
            )
        if "std_grayscale" in rates and "std_original" in rates:
            lines.append(
                f"Δ grayscale − std: {rates['std_grayscale'] - rates['std_original']:+.3f}"
            )
    lines.append("")
    lines.append(
        "Caveat: local 3B is position-biased and weak on geometry-fact; treat as directional "
        "mitigation pilot, not a substitute for cloud E8."
    )
    lines.append(f"Raw: `{RAW}`")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
