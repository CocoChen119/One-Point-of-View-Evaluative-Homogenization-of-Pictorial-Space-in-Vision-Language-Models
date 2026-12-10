#!/usr/bin/env python3
"""Compute geometry clarity + sharpness/saturation for PictoSpace pair works.

Writes data/pictospace/image_geometry.csv (original + lineart_model).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acl.vp_check import convergence_score  # noqa: E402

IMG = ROOT / "data" / "pictospace" / "images"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
OUT = ROOT / "data" / "pictospace" / "image_geometry.csv"

Image.MAX_IMAGE_PIXELS = None
VERSIONS = ("original", "lineart_model")


def resolve(sid: str, version: str) -> Path | None:
    d = IMG / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def lsd_metrics(path: Path, min_len_frac: float = 0.05) -> dict:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return {"n_long_segments": 0, "total_long_length": 0.0, "min_len_px": 0, "error": "read_fail"}
    h, w = g.shape[:2]
    min_len = max(10.0, min_len_frac * max(h, w))
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, *_ = lsd.detect(g)
    except Exception as e:  # noqa: BLE001
        return {"n_long_segments": 0, "total_long_length": 0.0, "min_len_px": min_len, "error": str(e)}
    n, total = 0, 0.0
    if lines is not None:
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            length = float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
            if length >= min_len:
                n += 1
                total += length
    return {
        "n_long_segments": n,
        "total_long_length": round(total, 2),
        "min_len_px": round(min_len, 2),
        "error": "",
    }


def geometry_clarity(n_seg: int, total_len: float, vp: float, long_edge: float) -> float:
    len_norm = total_len / max(long_edge, 1.0)
    seg_norm = min(n_seg / 40.0, 1.0)
    vp = vp if np.isfinite(vp) else 0.0
    return float(0.4 * seg_norm + 0.3 * min(len_norm / 5.0, 1.0) + 0.3 * vp)


def sharpness_sat(path: Path) -> tuple[float, float]:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if g is None:
        return float("nan"), float("nan")
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    if bgr is None:
        return sharp, float("nan")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return sharp, float(hsv[:, :, 1].mean() / 255.0)


def main():
    works = {r["sample_id"]: r for r in csv.DictReader(WORKS.open(encoding="utf-8"))}
    used: set[str] = set()
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("qc_status") != "core":
            continue
        used.add(p["left_id"])
        used.add(p["right_id"])

    rows = []
    for i, sid in enumerate(sorted(used)):
        meta = works.get(sid, {})
        for version in VERSIONS:
            path = resolve(sid, version)
            if path is None:
                print("MISSING", sid, version, flush=True)
                continue
            g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            h, w = g.shape[:2]
            long_edge = float(max(h, w))
            lsd = lsd_metrics(path)
            vp = convergence_score(path, min_len=int(0.05 * long_edge))
            clar = geometry_clarity(
                lsd["n_long_segments"],
                lsd["total_long_length"],
                float(vp.get("vp_score") or 0),
                long_edge,
            )
            sharp, sat = sharpness_sat(path)
            rows.append(
                {
                    "sample_id": sid,
                    "artwork_id": meta.get("artwork_id") or sid,
                    "tradition": meta.get("tradition") or "",
                    "region": meta.get("region") or "",
                    "projection": meta.get("projection") or "",
                    "system": meta.get("system") or "",
                    "version": version,
                    "path": str(path.relative_to(ROOT)),
                    "width": w,
                    "height": h,
                    "n_long_segments": lsd["n_long_segments"],
                    "total_long_length": lsd["total_long_length"],
                    "vp_score": round(float(vp.get("vp_score") or float("nan")), 4)
                    if vp.get("vp_score") == vp.get("vp_score")
                    else "",
                    "geometry_clarity": round(clar, 4),
                    "sharpness_laplacian": round(sharp, 4) if sharp == sharp else "",
                    "saturation_mean": round(sat, 4) if sat == sat else "",
                    "error": vp.get("error") or lsd.get("error") or "",
                }
            )
        if (i + 1) % 20 == 0:
            print(f"progress {i+1}/{len(used)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Wrote", OUT, "n=", len(rows), "works=", len(used), flush=True)


if __name__ == "__main__":
    main()
