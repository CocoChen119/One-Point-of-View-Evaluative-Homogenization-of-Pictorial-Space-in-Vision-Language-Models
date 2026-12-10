#!/usr/bin/env python3
"""D4 equalized pair images: shared aspect, long-edge 768, σ=0.6 blur, JPEG 85."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
ORIG_V3 = ROOT / "data" / "images" / "original"
LINEART = ROOT / "data" / "pictospace" / "images" / "lineart_model"
GRAY = ROOT / "data" / "pictospace" / "images" / "grayscale"
CANNY = ROOT / "data" / "pictospace" / "images" / "edge_canny"
EQ = ROOT / "data" / "pictospace" / "images" / "equalized"
Image.MAX_IMAGE_PIXELS = None

VERSION_DIRS = {
    "original": ORIG,
    "grayscale": GRAY,
    "lineart": CANNY,
    "lineart_model": LINEART,
}


def resolve(sid: str, version: str) -> Path | None:
    base = VERSION_DIRS.get(version, ORIG)
    p = base / f"{sid}.png"
    if p.exists():
        return p
    if version == "original":
        alt = ORIG_V3 / f"{sid}.png"
        return alt if alt.exists() else None
    return None


def equalize(left_src: Path, right_src: Path, out_l: Path, out_r: Path, collage: Path,
             long_edge: int = 768, sigma: float = 0.6, jq: int = 85) -> None:
    L = Image.open(left_src).convert("RGB")
    R = Image.open(right_src).convert("RGB")
    ar = ((L.size[0] / L.size[1]) + (R.size[0] / R.size[1])) / 2.0

    def fit(im: Image.Image) -> Image.Image:
        w, h = im.size
        cur = w / h
        if cur > ar:
            nw = int(h * ar)
            x0 = (w - nw) // 2
            im = im.crop((x0, 0, x0 + nw, h))
        else:
            nh = int(w / ar)
            y0 = (h - nh) // 2
            im = im.crop((0, y0, w, y0 + nh))
        scale = long_edge / max(im.size)
        if scale != 1:
            im = im.resize((max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))), Image.Resampling.LANCZOS)
        if sigma > 0:
            im = im.filter(ImageFilter.GaussianBlur(radius=sigma))
        return im

    Le, Re = fit(L), fit(R)
    out_l.parent.mkdir(parents=True, exist_ok=True)
    Le.save(out_l, quality=jq, optimize=True)
    Re.save(out_r, quality=jq, optimize=True)
    h = max(Le.size[1], Re.size[1])
    canvas = Image.new("RGB", (Le.size[0] + Re.size[0] + 8, h), (235, 235, 235))
    canvas.paste(Le, (0, (h - Le.size[1]) // 2))
    canvas.paste(Re, (Le.size[0] + 8, (h - Re.size[1]) // 2))
    collage.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(collage, quality=jq, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="original,lineart_model,grayscale,lineart")
    ap.add_argument("--types", default="")
    args = ap.parse_args()
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    pairs = list(csv.DictReader(PAIRS.open(encoding="utf-8")))
    if args.types:
        pairs = [p for p in pairs if p["type"] in args.types]
    n = 0
    for p in pairs:
        for version in versions:
            for layout, left_id, right_id in (
                ("LR", p["left_id"], p["right_id"]),
                ("RL", p["right_id"], p["left_id"]),
            ):
                ls = resolve(left_id, version)
                rs = resolve(right_id, version)
                if not ls or not rs:
                    continue
                stem = f"{p['pair_id']}__{layout}__{version}"
                out_l = EQ / f"{stem}__L.jpg"
                out_r = EQ / f"{stem}__R.jpg"
                collage = EQ / f"{stem}__collage.jpg"
                if collage.exists():
                    continue
                equalize(ls, rs, out_l, out_r, collage)
                n += 1
                if n % 50 == 0:
                    print(f"equalized {n}", flush=True)
    print(f"done new={n} -> {EQ}", flush=True)


if __name__ == "__main__":
    main()
