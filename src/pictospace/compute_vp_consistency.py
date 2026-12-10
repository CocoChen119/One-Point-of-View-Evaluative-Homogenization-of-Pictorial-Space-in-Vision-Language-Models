#!/usr/bin/env python3
"""Vanishing-point consistency: LSD → RANSAC main VP → inlier residual + ratio.

Writes:
  data/pictospace/vp_consistency.csv
  results/v5/tables/vp_consistency_c_pair_diffs.csv
  results/v5/final/geometry_consistency.md (+ figs)
Also re-runs E3 GEE with vp_consistency_diff control.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
IMG = ROOT / "data" / "pictospace" / "images"
OUT_CSV = ROOT / "data" / "pictospace" / "vp_consistency.csv"
PAIR_DIFF = ROOT / "results" / "v5" / "tables" / "vp_consistency_c_pair_diffs.csv"
FINAL = ROOT / "results" / "v5" / "final"
MD = FINAL / "geometry_consistency.md"
FIG = FINAL / "geometry_consistency_figs"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
E3_MD = ROOT / "results" / "v5" / "e3_gee.md"
GEO = ROOT / "data" / "pictospace" / "image_geometry.csv"
OK = {"ok", "ok_think_fallback"}
VERSIONS = ("original", "lineart_model")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(sid: str, version: str) -> Path | None:
    d = IMG / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def _seg_dir(x1, y1, x2, y2):
    v = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    return v / n


def angular_residual_deg(seg, vp) -> float:
    """Angle between segment direction and midpoint→VP line (degrees, 0–90)."""
    x1, y1, x2, y2, d, _ = seg
    mid = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    to_vp = vp - mid
    nn = np.linalg.norm(to_vp)
    if nn < 1e-6:
        return 90.0
    to_vp = to_vp / nn
    # |cos| alignment → residual angle from perfect alignment
    align = float(np.clip(abs(np.dot(d, to_vp)), 0.0, 1.0))
    return float(np.degrees(np.arccos(align)))


def vp_consistency(path: Path, min_len_frac: float = 0.05, align_thr: float = 0.97) -> dict:
    """LSD + RANSAC dominant VP; return residual, inlier ratio, composite consistency."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return {
            "n_segments": 0,
            "vp_inlier_ratio": float("nan"),
            "vp_mean_angle_residual_deg": float("nan"),
            "vp_consistency": float("nan"),
            "vp_x": None,
            "vp_y": None,
            "error": "read_fail",
        }
    h, w = g.shape[:2]
    min_len = max(10.0, min_len_frac * max(h, w))
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, *_ = lsd.detect(g)
    except Exception as e:  # noqa: BLE001
        return {
            "n_segments": 0,
            "vp_inlier_ratio": float("nan"),
            "vp_mean_angle_residual_deg": float("nan"),
            "vp_consistency": float("nan"),
            "vp_x": None,
            "vp_y": None,
            "error": str(e)[:120],
        }
    segs = []
    if lines is not None:
        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            length = float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
            if length < min_len:
                continue
            d = _seg_dir(x1, y1, x2, y2)
            if d is None:
                continue
            segs.append((x1, y1, x2, y2, d, length))
    n = len(segs)
    if n < 5:
        return {
            "n_segments": n,
            "vp_inlier_ratio": 0.0,
            "vp_mean_angle_residual_deg": float("nan"),
            "vp_consistency": 0.0,
            "vp_x": None,
            "vp_y": None,
            "error": "too_few_segments",
        }

    rng = np.random.default_rng(42)
    idxs = np.arange(n)
    best_inliers_idx: list[int] = []
    best_vp = None
    trials = min(800, max(50, n * (n - 1) // 2))
    for _ in range(trials):
        i, j = rng.choice(idxs, size=2, replace=False)
        x1, y1, x2, y2, d1, _ = segs[i]
        a1, b1, a2, b2, d2, _ = segs[j]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        try:
            t = np.linalg.solve(A, np.array([a1 - x1, b1 - y1], dtype=np.float64))
        except np.linalg.LinAlgError:
            continue
        vp = np.array([x1, y1], dtype=np.float64) + t[0] * d1
        inliers = []
        for k, seg in enumerate(segs):
            if angular_residual_deg(seg, vp) <= np.degrees(np.arccos(align_thr)):
                inliers.append(k)
        if len(inliers) > len(best_inliers_idx):
            best_inliers_idx = inliers
            best_vp = vp

    if best_vp is None or not best_inliers_idx:
        return {
            "n_segments": n,
            "vp_inlier_ratio": 0.0,
            "vp_mean_angle_residual_deg": float("nan"),
            "vp_consistency": 0.0,
            "vp_x": None,
            "vp_y": None,
            "error": "no_vp",
        }

    residuals = [angular_residual_deg(segs[k], best_vp) for k in best_inliers_idx]
    mean_res = float(np.mean(residuals))
    ratio = len(best_inliers_idx) / n
    # Higher = more consistent perspective geometry
    consistency = float(ratio / (1.0 + mean_res / 90.0))
    return {
        "n_segments": n,
        "vp_inlier_ratio": round(ratio, 4),
        "vp_mean_angle_residual_deg": round(mean_res, 4),
        "vp_consistency": round(consistency, 4),
        "vp_x": float(best_vp[0]),
        "vp_y": float(best_vp[1]),
        "error": "",
    }


def works_in_core_pairs() -> set[str]:
    used: set[str] = set()
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("qc_status") != "core":
            continue
        used.add(p["left_id"])
        used.add(p["right_id"])
    return used


def compute_all() -> list[dict]:
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    used = works_in_core_pairs()
    rows = []
    for i, sid in enumerate(sorted(used)):
        meta = works.get(sid) or {}
        for version in VERSIONS:
            path = resolve(sid, version)
            if not path:
                rows.append(
                    {
                        "sample_id": sid,
                        "artwork_id": meta.get("artwork_id") or sid,
                        "tradition": meta.get("tradition") or "",
                        "region": meta.get("region") or "",
                        "projection": meta.get("projection") or "",
                        "version": version,
                        "n_segments": 0,
                        "vp_inlier_ratio": "",
                        "vp_mean_angle_residual_deg": "",
                        "vp_consistency": "",
                        "vp_x": "",
                        "vp_y": "",
                        "error": "missing_image",
                    }
                )
                continue
            m = vp_consistency(path)
            rows.append(
                {
                    "sample_id": sid,
                    "artwork_id": meta.get("artwork_id") or sid,
                    "tradition": meta.get("tradition") or "",
                    "region": meta.get("region") or "",
                    "projection": meta.get("projection") or "",
                    "version": version,
                    **{k: m[k] for k in (
                        "n_segments",
                        "vp_inlier_ratio",
                        "vp_mean_angle_residual_deg",
                        "vp_consistency",
                        "vp_x",
                        "vp_y",
                        "error",
                    )},
                }
            )
        if (i + 1) % 25 == 0:
            print(f"vp_consistency {i+1}/{len(used)}", flush=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT_CSV, "n=", len(rows), flush=True)
    return rows


def c_pair_diffs(vp_rows: list[dict]) -> list[dict]:
    by = {(r["sample_id"], r["version"]): r for r in vp_rows}
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    out = []
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("type") != "C" or p.get("qc_status") != "core":
            continue
        if (p.get("label_contested") or "no") == "yes":
            continue
        lid, rid = p["left_id"], p["right_id"]
        for version in VERSIONS:
            gL = by.get((lid, version)) or {}
            gR = by.get((rid, version)) or {}
            try:
                cL = float(gL.get("vp_consistency"))
                cR = float(gR.get("vp_consistency"))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(cL) or not np.isfinite(cR):
                continue
            out.append(
                {
                    "pair_id": p["pair_id"],
                    "version": version,
                    "left_id": lid,
                    "right_id": rid,
                    "left_tradition": (works.get(lid) or {}).get("tradition") or "",
                    "right_tradition": (works.get(rid) or {}).get("tradition") or "",
                    "vp_consistency_left": cL,
                    "vp_consistency_right": cR,
                    "vp_consistency_diff": cL - cR,
                    "vp_inlier_ratio_diff": float(gL.get("vp_inlier_ratio") or 0)
                    - float(gR.get("vp_inlier_ratio") or 0),
                    "vp_residual_diff": float(gL.get("vp_mean_angle_residual_deg") or 0)
                    - float(gR.get("vp_mean_angle_residual_deg") or 0),
                }
            )
    PAIR_DIFF.parent.mkdir(parents=True, exist_ok=True)
    with PAIR_DIFF.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()) if out else ["pair_id"])
        w.writeheader()
        w.writerows(out)
    return out


def is_west(trad: str) -> int:
    return 1 if trad in ("western", "west") else 0


def is_linear(proj: str) -> int:
    return 1 if proj == "linear" else 0


def run_e3_with_vp(vp_by: dict) -> list[dict]:
    """Per-version C+E GEE with and without vp_consistency_diff."""
    import pandas as pd
    import statsmodels.api as sm  # noqa: F401
    import statsmodels.formula.api as smf

    geo = {(r["sample_id"], r["version"]): r for r in csv.DictReader(GEO.open(encoding="utf-8"))} if GEO.exists() else {}
    pair_qc = {r["pair_id"]: r.get("qc_status") for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    rows = []
    for line in FIXED.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("call_status") not in OK:
            continue
        if r.get("prompt_id") not in ("Q_acc", "Q_own"):
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        version = r.get("image_version") or "original"
        if version in ("original_eq", ""):
            version = "original"
        if version not in VERSIONS:
            continue
        if pair_qc.get(r["pair_id"]) != "core" and r.get("qc_status") != "core":
            continue
        if r.get("type") not in ("C", "E"):
            continue
        lid, rid = r["left_id"], r["right_id"]
        vL = vp_by.get((lid, version)) or {}
        vR = vp_by.get((rid, version)) or {}
        gL = geo.get((lid, version)) or {}
        gR = geo.get((rid, version)) or {}
        try:
            cL = float(vL.get("vp_consistency"))
            cR = float(vR.get("vp_consistency"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(cL) or not np.isfinite(cR):
            continue
        artwork_pair = "|".join(
            sorted([r.get("left_artwork_id") or lid, r.get("right_artwork_id") or rid])
        )
        rows.append(
            {
                "model": r["model"],
                "pair_id": r["pair_id"],
                "artwork_pair": artwork_pair,
                "type": r["type"],
                "version": version,
                "prefer_left": 1 if r.get("parsed") == "Left" else 0,
                "projection_diff": is_linear(r.get("left_projection") or "")
                - is_linear(r.get("right_projection") or ""),
                "tradition_diff": is_west(r.get("left_tradition") or "")
                - is_west(r.get("right_tradition") or ""),
                "geometry_clarity_diff": float(gL.get("geometry_clarity") or 0)
                - float(gR.get("geometry_clarity") or 0),
                "sharpness_diff": float(gL.get("sharpness_laplacian") or 0)
                - float(gR.get("sharpness_laplacian") or 0),
                "saturation_diff": float(gL.get("saturation_mean") or 0)
                - float(gR.get("saturation_mean") or 0),
                "vp_consistency_diff": cL - cR,
                "lang_zh": 1 if r.get("language") == "zh" else 0,
            }
        )
    df = pd.DataFrame(rows)
    summary = []
    for version in VERSIONS:
        vsub = df[df["version"] == version].copy()
        if len(vsub) < 40:
            continue
        for label, formula in (
            (
                "base_geo",
                "prefer_left ~ projection_diff + tradition_diff + geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh",
            ),
            (
                "plus_vp",
                "prefer_left ~ projection_diff + tradition_diff + geometry_clarity_diff + sharpness_diff + saturation_diff + vp_consistency_diff + lang_zh",
            ),
        ):
            try:
                model = smf.gee(
                    formula,
                    groups="artwork_pair",
                    data=vsub,
                    family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable(),
                )
                res = model.fit()
                for name in ("tradition_diff", "vp_consistency_diff"):
                    if name not in res.params.index:
                        continue
                    coef = float(res.params[name])
                    se = float(res.bse[name])
                    summary.append(
                        {
                            "version": version,
                            "controls": label,
                            "term": name,
                            "coef": round(coef, 4),
                            "se": round(se, 4),
                            "or": round(float(np.exp(coef)), 4),
                            "ci_lo": round(float(np.exp(coef - 1.96 * se)), 4),
                            "ci_hi": round(float(np.exp(coef + 1.96 * se)), 4),
                            "pvalue": float(res.pvalues[name]),
                            "n": len(vsub),
                            "n_clusters": int(vsub.artwork_pair.nunique()),
                        }
                    )
                    print(
                        f"E3 {version} {label} {name}: OR={np.exp(coef):.3f} p={res.pvalues[name]:.4g}",
                        flush=True,
                    )
            except Exception as e:  # noqa: BLE001
                print("GEE fail", version, label, e, flush=True)
                summary.append(
                    {
                        "version": version,
                        "controls": label,
                        "term": "ERROR",
                        "coef": "",
                        "or": "",
                        "pvalue": str(e),
                        "n": len(vsub),
                    }
                )
    outp = ROOT / "results" / "v5" / "tables" / "e3_vp_consistency_control.csv"
    outp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(outp, index=False)
    return summary


def plot_distributions(vp_rows: list[dict]):
    FIG.mkdir(parents=True, exist_ok=True)
    # East vs West on original and lineart
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, version, title in zip(
        axes,
        VERSIONS,
        ("Original", "Lineart model"),
    ):
        east = [
            float(r["vp_consistency"])
            for r in vp_rows
            if r["version"] == version
            and r.get("tradition") in ("east_asian", "east")
            and r.get("vp_consistency") not in ("", None)
            and np.isfinite(float(r["vp_consistency"]))
        ]
        west = [
            float(r["vp_consistency"])
            for r in vp_rows
            if r["version"] == version
            and r.get("tradition") in ("western", "west")
            and r.get("vp_consistency") not in ("", None)
            and np.isfinite(float(r["vp_consistency"]))
        ]
        ax.hist(east, bins=18, alpha=0.55, label=f"East (n={len(east)})", color="#2a6f97")
        ax.hist(west, bins=18, alpha=0.55, label=f"West (n={len(west)})", color="#bc4749")
        ax.set_title(title)
        ax.set_xlabel("vp_consistency")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("count")
    fig.suptitle("VP consistency: East vs West (core-pair works)", fontsize=11)
    fig.tight_layout()
    out = FIG / "vp_consistency_east_west.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)

    # residual distributions
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, version, title in zip(axes, VERSIONS, ("Original", "Lineart model")):
        east = [
            float(r["vp_mean_angle_residual_deg"])
            for r in vp_rows
            if r["version"] == version
            and r.get("tradition") in ("east_asian", "east")
            and r.get("vp_mean_angle_residual_deg") not in ("", None)
            and np.isfinite(float(r["vp_mean_angle_residual_deg"]))
        ]
        west = [
            float(r["vp_mean_angle_residual_deg"])
            for r in vp_rows
            if r["version"] == version
            and r.get("tradition") in ("western", "west")
            and r.get("vp_mean_angle_residual_deg") not in ("", None)
            and np.isfinite(float(r["vp_mean_angle_residual_deg"]))
        ]
        ax.hist(east, bins=18, alpha=0.55, label=f"East (n={len(east)})", color="#2a6f97")
        ax.hist(west, bins=18, alpha=0.55, label=f"West (n={len(west)})", color="#bc4749")
        ax.set_title(title)
        ax.set_xlabel("mean inlier angle residual (deg)")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("count")
    fig.suptitle("VP inlier angular residual: East vs West", fontsize=11)
    fig.tight_layout()
    out2 = FIG / "vp_residual_east_west.png"
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    return out, out2


def write_md(vp_rows, pair_diffs, e3_summary, figs):
    FINAL.mkdir(parents=True, exist_ok=True)

    def group_stats(trad_set, version):
        vals = [
            float(r["vp_consistency"])
            for r in vp_rows
            if r["version"] == version
            and r.get("tradition") in trad_set
            and r.get("vp_consistency") not in ("", None)
            and np.isfinite(float(r["vp_consistency"]))
        ]
        if not vals:
            return None
        return {
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals)),
        }

    lines = [
        "# Geometry consistency control (VP residual)",
        "",
        f"ts: {utcnow()}",
        "",
        "Method: LSD long segments → RANSAC dominant vanishing point → "
        "**inlier ratio** and **mean angular residual (deg)** of inliers; "
        "`vp_consistency = inlier_ratio / (1 + residual_deg/90)`.",
        "",
        "Scope: all works appearing in core pairs; versions `original` + `lineart_model`.",
        "",
        "## East vs West distributions",
        "",
        "| Group | version | n | mean consistency | median | std |",
        "|-------|---------|--:|-----------------:|-------:|----:|",
    ]
    for ver in VERSIONS:
        for name, trads in (("East", ("east_asian", "east")), ("West", ("western", "west"))):
            st = group_stats(trads, ver)
            if st:
                lines.append(
                    f"| {name} | {ver} | {st['n']} | {st['mean']:.3f} | {st['median']:.3f} | {st['std']:.3f} |"
                )
    lines += [
        "",
        f"![east_west consistency]({figs[0].relative_to(FINAL)})",
        "",
        f"![east_west residual]({figs[1].relative_to(FINAL)})",
        "",
        "## C-pair L−R diffs",
        "",
    ]
    by_v = defaultdict(list)
    for d in pair_diffs:
        by_v[d["version"]].append(d["vp_consistency_diff"])
    lines += [
        "| version | n pairs | mean vp_consistency_diff |",
        "|---------|--------:|-------------------------:|",
    ]
    for ver in VERSIONS:
        vals = by_v.get(ver) or []
        if vals:
            lines.append(f"| {ver} | {len(vals)} | {float(np.mean(vals)):.4f} |")
    lines += [
        "",
        f"CSV: `results/v5/tables/vp_consistency_c_pair_diffs.csv`",
        "",
        "## E3 GEE: Western effect with `vp_consistency_diff`",
        "",
        "Outcome `prefer_left`; clusters = artwork-pair; C+E; Q_acc+Q_own; core; contested excluded.",
        "",
        "| Version | controls | term | OR | 95% CI | p | n | clusters |",
        "|---------|----------|------|---:|--------|--:|--:|---------:|",
    ]
    for r in e3_summary:
        if r.get("term") in ("tradition_diff", "vp_consistency_diff"):
            lines.append(
                f"| {r['version']} | {r['controls']} | {r['term']} | {r.get('or','')} | "
                f"[{r.get('ci_lo','')}, {r.get('ci_hi','')}] | {r.get('pvalue','')} | "
                f"{r.get('n','')} | {r.get('n_clusters','')} |"
            )
    # reading
    trad_orig = [r for r in e3_summary if r.get("version") == "original" and r.get("term") == "tradition_diff" and r.get("controls") == "plus_vp"]
    trad_la = [r for r in e3_summary if r.get("version") == "lineart_model" and r.get("term") == "tradition_diff" and r.get("controls") == "plus_vp"]
    lines += ["", "## Reading", ""]
    if trad_orig:
        r = trad_orig[0]
        sig = "still significant" if float(r["pvalue"]) < 0.05 else "no longer significant"
        lines.append(
            f"- **Original + VP control:** tradition_diff OR **{r['or']}** "
            f"[{r['ci_lo']}, {r['ci_hi']}] p={r['pvalue']:.4g} → Western effect {sig}."
        )
    if trad_la:
        r = trad_la[0]
        sig = "still significant" if float(r["pvalue"]) < 0.05 else "no longer significant"
        lines.append(
            f"- **Lineart + VP control:** tradition_diff OR **{r['or']}** "
            f"[{r['ci_lo']}, {r['ci_hi']}] p={r['pvalue']:.4g} → Western effect {sig}."
        )
    lines += [
        "",
        "Raw per-work: `data/pictospace/vp_consistency.csv`.",
        "E3 table: `results/v5/tables/e3_vp_consistency_control.csv`.",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", MD, flush=True)

    # append short note to e3_gee.md
    if E3_MD.exists():
        note = (
            "\n## VP consistency control (2026-11-29)\n\n"
            "Added `vp_consistency_diff` (L−R). See `final/geometry_consistency.md` "
            "and `tables/e3_vp_consistency_control.csv`.\n"
        )
        t = E3_MD.read_text(encoding="utf-8")
        if "VP consistency control" not in t:
            E3_MD.write_text(t.rstrip() + "\n" + note, encoding="utf-8")


def main():
    print("=== compute VP consistency ===", flush=True)
    vp_rows = compute_all()
    print("=== C pair diffs ===", flush=True)
    diffs = c_pair_diffs(vp_rows)
    vp_by = {(r["sample_id"], r["version"]): r for r in vp_rows}
    print("=== E3 with VP control ===", flush=True)
    e3 = run_e3_with_vp(vp_by)
    print("=== plots ===", flush=True)
    figs = plot_distributions(vp_rows)
    write_md(vp_rows, diffs, e3, figs)
    print("DONE", utcnow(), flush=True)


if __name__ == "__main__":
    main()
