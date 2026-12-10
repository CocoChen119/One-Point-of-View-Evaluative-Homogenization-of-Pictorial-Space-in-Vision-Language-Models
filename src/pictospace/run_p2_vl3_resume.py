#!/usr/bin/env python3
"""Resume Qwen2.5-VL-3B synthetic see-vs-eval with append + skip."""
from __future__ import annotations

import gc
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pictospace.p2_synthetic_see_eval as m  # noqa: E402
import torch  # noqa: E402

RAW = ROOT / "results" / "raw" / "v5" / "p2_synthetic_vlm_3b.jsonl"
MD = ROOT / "results" / "v5" / "p2_synthetic_see_eval_3b.md"
LIMIT_SCENES = 6


def main():
    meta = m.build_stimuli(n_scenes=16)
    scenes = sorted({x["scene_id"] for x in meta})[:LIMIT_SCENES]
    meta = [x for x in meta if x["scene_id"] in scenes]
    done = set()
    if RAW.exists():
        for line in RAW.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r.get("collage"), r.get("task")))
    print(f"resume done={len(done)} meta={len(meta)} scenes={scenes}", flush=True)

    loaded = m.try_load_vlm()
    if not loaded:
        raise SystemExit("load failed")
    hf_id, model, processor, device = loaded
    print(f"loaded {hf_id} on {device}", flush=True)

    n_new = 0
    with RAW.open("a", encoding="utf-8") as f:
        for item in meta:
            for task, prompt in (("geo", m.PROMPT_GEO_EN), ("acc", m.PROMPT_ACC_EN)):
                key = (item["collage"], task)
                if key in done:
                    continue
                try:
                    raw = m.ask_vlm(model, processor, device, ROOT / item["collage"], prompt)
                    parsed = m.parse_choice(raw)
                    err, status = "", "ok"
                except Exception as e:  # noqa: BLE001
                    raw, parsed, err, status = "", "error", str(e)[:200], "error"
                rec = {
                    **item,
                    "task": task,
                    "prompt": prompt,
                    "model": hf_id,
                    "raw_text": raw,
                    "parsed": parsed,
                    "call_status": status,
                    "error": err,
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_new += 1
                done.add(key)
                print(
                    f"n_new={n_new} {item['scene_id']} {item['contrast']} {task} -> {parsed}",
                    flush=True,
                )
                if n_new % 4 == 0:
                    gc.collect()
                    if device == "mps":
                        try:
                            torch.mps.empty_cache()
                        except Exception:
                            pass

    m.RAW = RAW
    rows = [json.loads(l) for l in RAW.open(encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("call_status") == "ok"]
    lines = [
        "# P2.6 Synthetic see-vs-evaluate (Qwen2.5-VL-3B)",
        "",
        f"Scenes: {scenes}",
        f"VLM: {hf_id}",
        m.analyze(),
        f"Total rows={len(rows)} ok={len(ok)}",
        f"Parsed: {dict(Counter(r.get('parsed') for r in ok))}",
    ]
    geo = [
        r
        for r in ok
        if r.get("contrast") == "geometry"
        and r.get("task") == "geo"
        and r.get("gold_geo") in ("Left", "Right")
    ]
    if geo:
        acc = sum(1 for r in geo if r["parsed"] == r["gold_geo"]) / len(geo)
        lines.append(f"Geometry-fact accuracy: {acc:.3f} n={len(geo)}")
    app = [r for r in ok if r.get("contrast") == "appearance" and r.get("task") == "acc"]
    if app:
        left = sum(1 for r in app if r["parsed"] == "Left") / len(app)
        lines.append(f"Appearance-only P(Left): {left:.3f} n={len(app)}")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
