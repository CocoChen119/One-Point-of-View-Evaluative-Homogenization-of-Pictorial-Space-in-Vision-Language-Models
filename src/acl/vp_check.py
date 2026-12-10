"""Vanishing-point convergence score via LSD + RANSAC (filter only, not the label)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _seg_dir(x1, y1, x2, y2):
    v = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    return v / n


def convergence_score(image_path: str | Path, min_len: int = 30) -> dict:
    """Return convergence score in [0,1]: fraction of long segments supporting dominant VP."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"vp_score": float("nan"), "n_segments": 0, "error": "read_fail"}

    h, w = img.shape[:2]
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _, _, _ = lsd.detect(img)
    except Exception as e:  # noqa: BLE001
        return {"vp_score": float("nan"), "n_segments": 0, "error": str(e)}

    if lines is None or len(lines) == 0:
        return {"vp_score": 0.0, "n_segments": 0, "error": ""}

    segs = []
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if length < min_len:
            continue
        d = _seg_dir(x1, y1, x2, y2)
        if d is None:
            continue
        # skip near-horizontal/vertical-only noise somewhat: keep all for painting diversity
        segs.append((x1, y1, x2, y2, d, length))

    n = len(segs)
    if n < 5:
        return {"vp_score": 0.0, "n_segments": n, "error": "too_few_segments"}

    # Sample intersection of segment pairs as candidate VPs; score support
    rng = np.random.default_rng(42)
    idxs = np.arange(n)
    best_inliers = 0
    best_vp = None
    trials = min(800, n * (n - 1) // 2)
    for _ in range(trials):
        i, j = rng.choice(idxs, size=2, replace=False)
        x1, y1, x2, y2, d1, _ = segs[i]
        a1, b1, a2, b2, d2, _ = segs[j]
        # line forms: p + t d
        # solve intersection
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, np.array([a1 - x1, b1 - y1]))
        vp = np.array([x1, y1]) + t[0] * d1
        # ignore VPs extremely close / inside tiny region of midpoint clutter? allow outside frame
        inliers = 0
        for x1s, y1s, x2s, y2s, ds, _ in segs:
            mid = np.array([(x1s + x2s) / 2, (y1s + y2s) / 2])
            to_vp = vp - mid
            nn = np.linalg.norm(to_vp)
            if nn < 1e-6:
                continue
            to_vp /= nn
            # alignment of segment direction with line to VP
            align = abs(np.dot(ds, to_vp))
            if align > 0.97:  # ~14 degrees
                inliers += 1
        if inliers > best_inliers:
            best_inliers = inliers
            best_vp = vp

    score = best_inliers / n if n else 0.0
    return {
        "vp_score": float(score),
        "n_segments": int(n),
        "vp_x": float(best_vp[0]) if best_vp is not None else None,
        "vp_y": float(best_vp[1]) if best_vp is not None else None,
        "error": "",
    }


def apply_percentile_filter(
    rows: list[dict],
    linear_min_percentile: float = 40,
    nonlinear_max_percentile: float = 60,
    min_segments: int = 20,
) -> list[dict]:
    """Mark inconsistent samples; does not delete — sets vp_inconsistent flag."""
    lin = [r for r in rows if r.get("projection") == "linear" and np.isfinite(float(r.get("vp_score", "nan")))]
    non = [r for r in rows if r.get("projection") == "nonlinear" and np.isfinite(float(r.get("vp_score", "nan")))]
    lin_thr = np.percentile([float(r["vp_score"]) for r in lin], linear_min_percentile) if lin else 0
    non_thr = np.percentile([float(r["vp_score"]) for r in non], nonlinear_max_percentile) if non else 1

    out = []
    for r in rows:
        r = dict(r)
        score = float(r.get("vp_score", "nan"))
        nseg = int(float(r.get("n_segments") or 0))
        inconsistent = False
        reason = ""
        if nseg < min_segments:
            inconsistent = True
            reason = "too_few_segments"
        elif r.get("projection") == "linear" and np.isfinite(score) and score < lin_thr:
            inconsistent = True
            reason = f"linear_low_vp<{lin_thr:.3f}"
        elif r.get("projection") == "nonlinear" and np.isfinite(score) and score > non_thr:
            inconsistent = True
            reason = f"nonlinear_high_vp>{non_thr:.3f}"
        r["vp_inconsistent"] = "yes" if inconsistent else "no"
        r["vp_filter_reason"] = reason
        r["vp_linear_thr"] = f"{lin_thr:.4f}"
        r["vp_nonlinear_thr"] = f"{non_thr:.4f}"
        r["in_main_analysis"] = "no" if inconsistent else "yes"
        out.append(r)
    return out
