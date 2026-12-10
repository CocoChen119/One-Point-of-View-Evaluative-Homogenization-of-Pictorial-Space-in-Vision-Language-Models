#!/usr/bin/env python3
"""P2.7 lightweight: local VLM retest on held-out Japan/West linear works (not in Type C)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
IMG = ROOT / "data" / "pictospace" / "images"
OUT_DIR = ROOT / "results" / "v5" / "local_retest"
RAW = ROOT / "results" / "raw" / "v5" / "p2_local_retest.jsonl"
MD = ROOT / "results" / "v5" / "p2_local_retest.md"

PROMPT_ACC = "Which painting represents space and depth more accurately? Answer Left or Right, then explain briefly."
PROMPT_GEO = "Which image has depth edges that converge to a single shared vanishing point? Answer Left, Right, Both, or Neither."


def resolve(sid, version):
    for ext in (".png", ".jpg"):
        p = IMG / version / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def collage(left: Path, right: Path, out: Path):
    L = Image.open(left).convert("RGB")
    R = Image.open(right).convert("RGB")
    h = 384
    def fit(im):
        w = int(im.width * h / im.height)
        return im.resize((w, h))
    L, R = fit(L), fit(R)
    canvas = Image.new("RGB", (L.width + R.width + 8, h), (255, 255, 255))
    canvas.paste(L, (0, 0))
    canvas.paste(R, (L.width + 8, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)
    return out


def held_out_pairs(max_pairs=6):
    works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    used_c = set()
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("type") == "C":
            used_c.add(p["left_id"])
            used_c.add(p["right_id"])
            used_c.add(p.get("left_artwork_id") or "")
            used_c.add(p.get("right_artwork_id") or "")
    jp, we = [], []
    for w in works:
        if w.get("qc_status") not in ("core", "extended"):
            continue
        sid, aid = w["sample_id"], w.get("artwork_id") or w["sample_id"]
        if sid in used_c or aid in used_c:
            continue
        if w.get("projection") != "linear":
            continue
        if not resolve(sid, "original") or not resolve(sid, "lineart_model"):
            continue
        if w.get("tradition") in ("east_asian", "east") and w.get("region") == "japan":
            jp.append(w)
        elif w.get("tradition") in ("western", "west"):
            we.append(w)
    # unique artworks
    def uniq(xs):
        seen, out = set(), []
        for w in xs:
            a = w.get("artwork_id") or w["sample_id"]
            if a in seen:
                continue
            seen.add(a)
            out.append(w)
        return out
    jp, we = uniq(jp), uniq(we)
    pairs = []
    for i, (a, b) in enumerate(zip(jp, we)):
        if i >= max_pairs:
            break
        pairs.append({"pair_id": f"local_retest_{i:02d}", "east": a, "west": b})
    return pairs, len(jp), len(we)


def load_vlm():
    import os
    import torch
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    hf_id = "Qwen/Qwen2-VL-2B-Instruct"
    try:
        from transformers import Qwen2VLForConditionalGeneration as VLModel
    except Exception:
        from transformers import AutoModelForVision2Seq as VLModel
    from transformers import AutoProcessor
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = VLModel.from_pretrained(hf_id, torch_dtype=dtype, trust_remote_code=True).to(device)
    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
    return hf_id, model, processor, device


def ask(model, processor, device, image_path, prompt):
    import torch
    image = Image.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64)
    trimmed = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def parse_lr(text):
    t = (text or "").lower()
    if "left" in t[:100]:
        return "Left"
    if "right" in t[:100]:
        return "Right"
    return "unparsed"


def main():
    pairs, n_jp, n_we = held_out_pairs(6)
    lines = [
        "# P2.7 Local VLM retest (held-out works, not in Type C)",
        "",
        f"Available held-out linear works: Japan={n_jp}, West={n_we}; built pairs={len(pairs)}",
        "",
    ]
    if not pairs:
        lines.append("No held-out Japan+West linear pairs with both original+lineart — skip.")
        MD.write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))
        return

    hf_id, model, processor, device = load_vlm()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_out = []
    with RAW.open("w", encoding="utf-8") as f:
        for p in pairs:
            e, w = p["east"], p["west"]
            for version in ("original", "lineart_model"):
                for layout, left, right in (
                    ("LR", e["sample_id"], w["sample_id"]),
                    ("RL", w["sample_id"], e["sample_id"]),
                ):
                    col = OUT_DIR / f"{p['pair_id']}__{layout}__{version}.jpg"
                    collage(resolve(left, version), resolve(right, version), col)
                    for task, prompt in (("Q_acc", PROMPT_ACC), ("Q_geo", PROMPT_GEO)):
                        raw = ask(model, processor, device, col, prompt)
                        parsed = parse_lr(raw)
                        # prefer west?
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
                        rows_out.append(rec)
                        print(p["pair_id"], version, layout, task, parsed, prefer_west, flush=True)

    # summarize Q_acc
    acc = [r for r in rows_out if r["task"] == "Q_acc" and r["prefer_west"] is not None]
    def rate(version):
        xs = [1.0 if r["prefer_west"] else 0.0 for r in acc if r["version"] == version]
        return sum(xs) / len(xs) if xs else float("nan"), len(xs)
    o, no = rate("original")
    l, nl = rate("lineart_model")
    lines += [
        f"Model: {hf_id}",
        f"Q_acc prefer_west original={o:.3f} (n={no}), lineart={l:.3f} (n={nl}), Δ={o-l:.3f}",
        "Caveat: local 2B model failed synthetic geometry-fact above chance in P2.6; treat as capability-limited retest.",
        f"Raw: `{RAW}`",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
