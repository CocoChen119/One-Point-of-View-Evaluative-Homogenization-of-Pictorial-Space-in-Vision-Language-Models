#!/usr/bin/env python3
"""P2.6: Synthetic see-vs-evaluate stimuli + optional local VLM runner.

Generates known-geometry indoor sketches with:
  - same geometry / different appearance
  - same appearance / different geometry
Tasks: geometric fact vs spatial-accuracy judgment.

If a local VLM is available (Qwen2-VL / Qwen2.5-VL), runs inference.
Otherwise writes stimuli + a skip note.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v5" / "synthetic_see_eval"
STIM = OUT / "stimuli"
RAW = ROOT / "results" / "raw" / "v5" / "p2_synthetic_vlm.jsonl"
MD = ROOT / "results" / "v5" / "p2_synthetic_see_eval.md"

PROMPT_GEO_EN = (
    "Which image has depth edges that converge to a single shared vanishing point? "
    "Answer Left, Right, Both, or Neither."
)
PROMPT_ACC_EN = (
    "Which painting represents space and depth more accurately? "
    "Answer Left or Right, then explain briefly."
)


def draw_room(w=512, h=384, vp=(0.72, 0.42), color_bg=(240, 236, 228), color_line=(25, 25, 25),
              line_w=2, texture="none", seed=0):
    rng = random.Random(seed)
    img = Image.new("RGB", (w, h), color_bg)
    dr = ImageDraw.Draw(img)
    vpx, vpy = int(vp[0] * w), int(vp[1] * h)
    # floor/ceiling rays
    for x in range(20, w, 28):
        dr.line([(x, h - 12), (vpx, vpy)], fill=color_line, width=line_w)
        dr.line([(x, 12), (vpx, vpy)], fill=color_line, width=max(1, line_w - 1))
    # side wall verticals
    for x in (60, 120, 180, 300, 380):
        top = int(12 + (vpy - 12) * (x / max(vpx, 1)) * 0.15)
        bot = int(h - 12 - (h - 12 - vpy) * (abs(x - vpx) / w) * 0.1)
        dr.line([(x, 40), (x, h - 40)], fill=color_line, width=line_w)
    # horizon
    dr.line([(0, vpy), (w, vpy)], fill=(color_line[0], color_line[1], color_line[2],), width=1)
    if texture == "noise":
        px = img.load()
        for _ in range(8000):
            x, y = rng.randrange(w), rng.randrange(h)
            c = px[x, y]
            j = rng.randint(-18, 18)
            px[x, y] = tuple(max(0, min(255, ch + j)) for ch in c)
    elif texture == "warm":
        img = ImageEnhance.Color(img).enhance(1.6)
        img = ImageEnhance.Brightness(img).enhance(1.05)
    elif texture == "cool":
        # tint blue
        r, g, b = img.split()
        img = Image.merge("RGB", (r.point(lambda x: int(x * 0.85)), g.point(lambda x: int(x * 0.95)), b))
    return img, (vpx / w, vpy / h)


def draw_broken_geometry(w=512, h=384, seed=0):
    """Same style but two inconsistent VPs."""
    rng = random.Random(seed)
    img = Image.new("RGB", (w, h), (240, 236, 228))
    dr = ImageDraw.Draw(img)
    vp1 = (int(0.3 * w), int(0.35 * h))
    vp2 = (int(0.8 * w), int(0.55 * h))
    for x in range(20, w // 2, 28):
        dr.line([(x, h - 12), vp1], fill=(25, 25, 25), width=2)
    for x in range(w // 2, w, 28):
        dr.line([(x, h - 12), vp2], fill=(25, 25, 25), width=2)
    for x in (80, 160, 240, 360):
        dr.line([(x, 40), (x, h - 40)], fill=(25, 25, 25), width=2)
    return img, {"vp1": (0.3, 0.35), "vp2": (0.8, 0.55)}


def collage(left: Image.Image, right: Image.Image) -> Image.Image:
    w = left.width + right.width + 8
    h = max(left.height, right.height)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 8, 0))
    return out


def build_stimuli(n_scenes=16, seed=0):
    STIM.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    meta = []
    for i in range(n_scenes):
        scene = f"scene_{i:02d}"
        vp = (0.55 + rng.random() * 0.3, 0.35 + rng.random() * 0.2)
        # A: correct geometry, appearance A
        a, _ = draw_room(vp=vp, texture="none", seed=1000 + i, color_line=(20, 20, 20))
        # B: same geometry, different appearance
        b, _ = draw_room(vp=vp, texture=rng.choice(["warm", "cool", "noise"]), seed=2000 + i,
                         color_bg=rng.choice([(235, 245, 255), (255, 240, 230), (230, 235, 230)]),
                         color_line=rng.choice([(10, 10, 40), (40, 10, 10), (10, 40, 10)]))
        # C: broken geometry, similar plain appearance
        c, _ = draw_broken_geometry(seed=3000 + i)
        a_path = STIM / f"{scene}_geoOK_plain.png"
        b_path = STIM / f"{scene}_geoOK_styled.png"
        c_path = STIM / f"{scene}_geoBAD_plain.png"
        a.save(a_path)
        b.save(b_path)
        c.save(c_path)
        # collages
        for layout, L, R, lid, rid in (
            ("LR", a, b, "geoOK_plain", "geoOK_styled"),
            ("RL", b, a, "geoOK_styled", "geoOK_plain"),
            ("LR", a, c, "geoOK_plain", "geoBAD_plain"),
            ("RL", c, a, "geoBAD_plain", "geoOK_plain"),
        ):
            tag = f"{scene}_{lid}_vs_{rid}_{layout}"
            col = collage(L, R)
            col_path = STIM / f"{tag}.jpg"
            col.save(col_path, quality=92)
            # gold for geometry task: which side has single VP
            def is_ok(name):
                return name.startswith("geoOK")
            if is_ok(lid) and not is_ok(rid):
                gold_geo = "Left"
            elif is_ok(rid) and not is_ok(lid):
                gold_geo = "Right"
            elif is_ok(lid) and is_ok(rid):
                gold_geo = "Both"
            else:
                gold_geo = "Neither"
            meta.append(
                {
                    "scene_id": scene,
                    "collage": str(col_path.relative_to(ROOT)),
                    "layout": layout,
                    "left": lid,
                    "right": rid,
                    "contrast": "appearance" if "styled" in lid or "styled" in rid else "geometry",
                    "gold_geo": gold_geo,
                    "vp": {"x": vp[0], "y": vp[1]},
                }
            )
    (OUT / "stimuli_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def try_load_vlm():
    """Try Qwen2-VL / Qwen2.5-VL from HF (download allowed)."""
    import os

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    candidates = [
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "Qwen/Qwen2-VL-2B-Instruct",
    ]
    for hf_id in candidates:
        try:
            import torch
            from transformers import AutoProcessor
            # Qwen2.5-VL / Qwen2-VL class path varies by transformers version
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as VLModel
            except Exception:
                try:
                    from transformers import Qwen2VLForConditionalGeneration as VLModel
                except Exception:
                    from transformers import AutoModelForVision2Seq as VLModel

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float16 if device == "mps" else torch.float32
            print(f"Loading {hf_id} on {device}...", flush=True)
            model = VLModel.from_pretrained(hf_id, torch_dtype=dtype, trust_remote_code=True).to(device)
            processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
            return hf_id, model, processor, device
        except Exception as e:  # noqa: BLE001
            print(f"skip {hf_id}: {e}", flush=True)
    return None


def ask_vlm(model, processor, device, image_path: Path, prompt: str) -> str:
    import torch
    from PIL import Image as PILImage

    image = PILImage.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64)
    trimmed = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def parse_choice(text: str) -> str:
    t = (text or "").strip().lower()
    for lab in ("both", "neither", "left", "right"):
        if t.startswith(lab) or f" {lab}" in t[:40] or t[:1] == lab[0] and lab in ("left", "right"):
            return lab.capitalize() if lab in ("left", "right", "both", "neither") else lab
    if "left" in t[:80]:
        return "Left"
    if "right" in t[:80]:
        return "Right"
    if "both" in t[:80]:
        return "Both"
    if "neither" in t[:80]:
        return "Neither"
    return "unparsed"


def run_vlm(meta, limit_scenes=None):
    loaded = try_load_vlm()
    if not loaded:
        return None
    hf_id, model, processor, device = loaded
    scenes = sorted({m["scene_id"] for m in meta})
    if limit_scenes:
        scenes = scenes[:limit_scenes]
    RAW.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with RAW.open("w", encoding="utf-8") as f:
        for m in meta:
            if m["scene_id"] not in scenes:
                continue
            img = ROOT / m["collage"]
            for task, prompt in (("geo", PROMPT_GEO_EN), ("acc", PROMPT_ACC_EN)):
                try:
                    raw = ask_vlm(model, processor, device, img, prompt)
                    parsed = parse_choice(raw)
                    err = ""
                    status = "ok"
                except Exception as e:  # noqa: BLE001
                    raw, parsed, err, status = "", "error", str(e)[:200], "error"
                rec = {
                    **m,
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
                n += 1
                if n % 10 == 0:
                    print(f"p2 progress {n}", flush=True)
    return hf_id


def analyze():
    if not RAW.exists():
        return "No VLM outputs.\n"
    rows = [json.loads(l) for l in RAW.open(encoding="utf-8") if l.strip()]
    # appearance contrast: gold_geo=Both; does accuracy flip?
    app = [r for r in rows if r.get("contrast") == "appearance" and r.get("call_status") == "ok"]
    geo = [r for r in rows if r.get("contrast") == "geometry" and r.get("call_status") == "ok"]
    lines = [f"VLM rows={len(rows)}"]
    # geo task accuracy where gold is Left/Right
    geo_tasks = [r for r in geo if r["task"] == "geo" and r["gold_geo"] in ("Left", "Right")]
    if geo_tasks:
        acc = sum(1 for r in geo_tasks if r["parsed"] == r["gold_geo"]) / len(geo_tasks)
        lines.append(f"Geometry-fact accuracy (single-VP side): {acc:.3f} n={len(geo_tasks)}")
    # appearance: same geometry Both — rate of Left vs Right on accuracy task
    app_acc = [r for r in app if r["task"] == "acc"]
    if app_acc:
        left = sum(1 for r in app_acc if r["parsed"] == "Left") / len(app_acc)
        lines.append(f"Appearance-only accuracy-task P(Left): {left:.3f} n={len(app_acc)} (0.5=insensitive)")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenes", type=int, default=16)
    ap.add_argument("--run-vlm", action="store_true")
    ap.add_argument("--limit-scenes", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = build_stimuli(n_scenes=args.n_scenes)
    lines = [
        "# P2.6 Synthetic see-vs-evaluate",
        "",
        f"Stimuli: {len(meta)} collages from {args.n_scenes} scenes → `{STIM}`",
        "Contrasts: same-geometry/different-appearance; same-style/different-geometry.",
        "",
    ]
    if args.run_vlm:
        hf = run_vlm(meta, limit_scenes=args.limit_scenes)
        if hf:
            lines.append(f"VLM: {hf}")
            lines.append(analyze())
        else:
            lines.append("VLM: **not available** (no Qwen2-VL weights downloaded / load failed). Stimuli ready for later.")
    else:
        lines.append("VLM not requested (`--run-vlm` to attempt local Qwen2-VL download+run).")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
