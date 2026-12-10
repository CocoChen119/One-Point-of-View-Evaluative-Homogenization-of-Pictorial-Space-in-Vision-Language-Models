#!/usr/bin/env python3
"""D4: Ensure grayscale/canny exist; generate controlnet_aux lineart_model for pair works."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data" / "pictospace" / "images"
ORIG = IMG / "original"
GRAY = IMG / "grayscale"
CANNY = IMG / "edge_canny"
LINEART = IMG / "lineart_model"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
Image.MAX_IMAGE_PIXELS = None


def pair_sids(types: str | None) -> list[str]:
    rows = list(csv.DictReader(PAIRS.open(encoding="utf-8")))
    sids = set()
    for r in rows:
        if types and r["type"] not in types:
            continue
        sids.add(r["left_id"])
        sids.add(r["right_id"])
    return sorted(sids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="CE", help="pair types needing model lineart (default CE)")
    ap.add_argument("--all-pairs", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    types = None if args.all_pairs else args.types
    sids = pair_sids(types)
    if args.limit:
        sids = sids[: args.limit]
    LINEART.mkdir(parents=True, exist_ok=True)
    print(f"lineart targets: {len(sids)}", flush=True)
    print("loading LineartDetector…", flush=True)
    from controlnet_aux import LineartDetector

    detector = LineartDetector.from_pretrained("lllyasviel/Annotators")
    n_ok = n_skip = n_miss = 0
    for sid in sids:
        dest = LINEART / f"{sid}.png"
        if dest.exists():
            n_skip += 1
            continue
        src = ORIG / f"{sid}.png"
        if not src.exists():
            alt = ROOT / "data" / "images" / "original" / f"{sid}.png"
            src = alt if alt.exists() else src
        if not src.exists():
            print("MISSING", sid, flush=True)
            n_miss += 1
            continue
        im = Image.open(src).convert("RGB")
        w, h = im.size
        long_edge = max(w, h)
        if long_edge > 1280:
            scale = 1280 / long_edge
            im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        out = detector(im)
        if not isinstance(out, Image.Image):
            out = Image.fromarray(out)
        out.convert("RGB").save(dest)
        n_ok += 1
        print("OK", sid, out.size, flush=True)
    print(f"done ok={n_ok} skip={n_skip} miss={n_miss} -> {LINEART}", flush=True)


if __name__ == "__main__":
    main()
