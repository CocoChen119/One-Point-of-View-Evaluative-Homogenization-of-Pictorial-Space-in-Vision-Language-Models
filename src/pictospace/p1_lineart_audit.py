#!/usr/bin/env python3
"""P1.4: Audit what lineart preserves (automatic geometry proxies; no human labels)."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))
from acl.vp_check import convergence_score  # noqa: E402

IMG = ROOT / "data" / "pictospace" / "images"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
SYN = ROOT / "results" / "v5" / "synthetic_geo"
MD = ROOT / "results" / "v5" / "p1_lineart_audit.md"
OK = {"ok", "ok_think_fallback"}

VERSIONS = ("original", "grayscale", "edge_canny", "lineart_model")


def resolve(sid: str, version: str) -> Path | None:
    d = IMG / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def lsd_segments(path: Path, min_len_frac=0.05):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return [], (0, 0)
    h, w = g.shape[:2]
    min_len = max(10.0, min_len_frac * max(h, w))
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, *_ = lsd.detect(g)
    except Exception:
        return [], (h, w)
    segs = []
    if lines is not None:
        for ln in lines:
            x1, y1, x2, y2 = map(float, ln[0])
            length = math.hypot(x2 - x1, y2 - y1)
            if length >= min_len:
                segs.append((x1, y1, x2, y2, length))
    return segs, (h, w)


def dominant_vp(segs, shape, trials=600, seed=0):
    """Return best VP (x,y), n_support, status."""
    h, w = shape
    n = len(segs)
    if n < 6:
        return None, 0, "uncertain_few_segments"
    rng = np.random.default_rng(seed)
    best_inliers, best_vp = 0, None
    idxs = np.arange(n)
    for _ in range(min(trials, max(50, n * 5))):
        i, j = rng.choice(idxs, size=2, replace=False)
        x1, y1, x2, y2, _ = segs[i]
        a1, b1, a2, b2, _ = segs[j]
        d1 = np.array([x2 - x1, y2 - y1], dtype=float)
        d2 = np.array([a2 - a1, b2 - b1], dtype=float)
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        d1 /= n1
        d2 /= n2
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, np.array([a1 - x1, b1 - y1]))
        vp = np.array([x1, y1]) + t[0] * d1
        inliers = 0
        for x1s, y1s, x2s, y2s, _ in segs:
            mid = np.array([(x1s + x2s) / 2, (y1s + y2s) / 2])
            ds = np.array([x2s - x1s, y2s - y1s], dtype=float)
            nn = np.linalg.norm(ds)
            if nn < 1e-6:
                continue
            ds /= nn
            to_vp = vp - mid
            tn = np.linalg.norm(to_vp)
            if tn < 1e-6:
                continue
            to_vp /= tn
            if abs(np.dot(ds, to_vp)) > 0.97:
                inliers += 1
        if inliers > best_inliers:
            best_inliers, best_vp = inliers, vp
    if best_vp is None:
        return None, 0, "uncertain_no_vp"
    # normalize coords to [0,1] relative to image
    vx, vy = float(best_vp[0]) / max(w, 1), float(best_vp[1]) / max(h, 1)
    frac = best_inliers / n
    status = "ok" if frac >= 0.25 and best_inliers >= 6 else "uncertain_weak_support"
    # multiple candidates heuristic: if support < 40% keep uncertain
    if frac < 0.2:
        status = "uncertain_weak_support"
    return (vx, vy), best_inliers, status


def measure(path: Path):
    segs, shape = lsd_segments(path)
    vp, n_sup, status = dominant_vp(segs, shape)
    vp_meta = convergence_score(path, min_len=max(10, int(0.05 * max(shape))))
    return {
        "n_segments": len(segs),
        "vp_x": vp[0] if vp else "",
        "vp_y": vp[1] if vp else "",
        "n_support": n_sup,
        "support_frac": round(n_sup / len(segs), 4) if segs else 0.0,
        "vp_status": status,
        "vp_score_proxy": round(float(vp_meta.get("vp_score") or 0), 4)
        if vp_meta.get("vp_score") == vp_meta.get("vp_score")
        else "",
    }


def make_synthetic():
    """Known-geometry room: single VP at (0.7, 0.45)."""
    SYN.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    vp = (int(0.7 * w), int(0.45 * h))
    img = Image.new("RGB", (w, h), (245, 242, 235))
    dr = ImageDraw.Draw(img)
    # floor / ceiling lines to VP
    for x in range(40, w, 40):
        dr.line([(x, h - 20), vp], fill=(30, 30, 30), width=2)
        dr.line([(x, 20), vp], fill=(60, 60, 60), width=1)
    for y in range(40, h, 40):
        dr.line([(20, y), vp], fill=(40, 40, 40), width=1)
    # verticals
    for x in (80, 160, 240, 400):
        dr.line([(x, 40), (x, h - 40)], fill=(20, 20, 20), width=2)
    path = SYN / "synth_one_vp.png"
    img.save(path)
    # also a multi-VP messy one
    img2 = Image.new("RGB", (w, h), (245, 242, 235))
    dr2 = ImageDraw.Draw(img2)
    for vp2 in [(100, 100), (500, 120), (320, 400)]:
        for x in range(0, w, 50):
            dr2.line([(x, h - 10), vp2], fill=(30, 30, 30), width=1)
    path2 = SYN / "synth_multi_vp.png"
    img2.save(path2)
    m1 = measure(path)
    m2 = measure(path2)
    ok = m1["vp_status"] == "ok" and abs(float(m1["vp_x"]) - 0.7) < 0.15 and abs(float(m1["vp_y"]) - 0.45) < 0.15
    return {"synth_one_vp": m1, "synth_multi_vp": m2, "one_vp_recovered": ok, "paths": [str(path), str(path2)]}


def select_artworks():
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    pairs = [p for p in csv.DictReader(PAIRS.open(encoding="utf-8")) if p.get("type") == "C" and p.get("qc_status") == "core" and p.get("label_contested") != "yes"]
    # collect sample_ids by group
    groups = {"japan": {}, "china_court_hybrid": {}, "western": {}}
    for p in pairs:
        for sid in (p["left_id"], p["right_id"]):
            w = works.get(sid, {})
            aid = w.get("artwork_id") or sid
            trad, region = w.get("tradition"), w.get("region")
            if trad in ("east_asian", "east") and region == "japan":
                groups["japan"].setdefault(aid, sid)
            elif trad in ("east_asian", "east") and region == "china_court_hybrid":
                groups["china_court_hybrid"].setdefault(aid, sid)
            elif trad in ("western", "west"):
                groups["western"].setdefault(aid, sid)
    selected = []
    for g, mapping in groups.items():
        for aid, sid in sorted(mapping.items()):
            # prefer sample that has all versions
            if all(resolve(sid, v) for v in VERSIONS):
                selected.append({"group": g, "artwork_id": aid, "sample_id": sid})
            else:
                # still include if original+lineart exist
                if resolve(sid, "original") and resolve(sid, "lineart_model"):
                    selected.append({"group": g, "artwork_id": aid, "sample_id": sid})
    return selected


def audit_all(selected):
    rows = []
    for item in selected:
        sid = item["sample_id"]
        base = None
        per = {}
        for v in VERSIONS:
            path = resolve(sid, v)
            if not path:
                per[v] = None
                continue
            m = measure(path)
            m["path"] = str(path.relative_to(ROOT))
            per[v] = m
            if v == "original":
                base = m
        # changes orig → lineart
        la = per.get("lineart_model")
        row = {
            **item,
            "n_seg_original": base["n_segments"] if base else "",
            "n_seg_lineart": la["n_segments"] if la else "",
            "n_seg_canny": (per.get("edge_canny") or {}).get("n_segments", ""),
            "n_seg_gray": (per.get("grayscale") or {}).get("n_segments", ""),
            "vp_status_original": base["vp_status"] if base else "missing",
            "vp_status_lineart": la["vp_status"] if la else "missing",
            "n_support_original": base["n_support"] if base else "",
            "n_support_lineart": la["n_support"] if la else "",
            "support_frac_original": base["support_frac"] if base else "",
            "support_frac_lineart": la["support_frac"] if la else "",
            "vp_score_original": base["vp_score_proxy"] if base else "",
            "vp_score_lineart": la["vp_score_proxy"] if la else "",
        }
        if base and la and base.get("vp_x") != "" and la.get("vp_x") != "":
            dx = float(la["vp_x"]) - float(base["vp_x"])
            dy = float(la["vp_y"]) - float(base["vp_y"])
            row["vp_shift"] = round(math.hypot(dx, dy), 4)
        else:
            row["vp_shift"] = ""
        if base and la and base["n_segments"]:
            row["seg_retention"] = round(la["n_segments"] / max(base["n_segments"], 1), 4)
        else:
            row["seg_retention"] = ""
        # geo-change proxy: combine seg retention drop + vp shift / support drop
        change = 0.0
        if row["seg_retention"] != "":
            change += max(0.0, 1.0 - float(row["seg_retention"]))
        if row["vp_shift"] != "":
            change += min(1.0, float(row["vp_shift"]))
        if base and la:
            change += abs(float(base["support_frac"]) - float(la["support_frac"]))
        row["geo_change_proxy"] = round(change, 4)
        if row["vp_status_original"] != "ok" or row["vp_status_lineart"] in ("missing",):
            row["audit_flag"] = "uncertain"
        else:
            row["audit_flag"] = "measured"
        rows.append(row)
    return rows


def case_sheet(rows, n=6):
    """Sample low/mid/high geo_change examples into one figure."""
    measured = [r for r in rows if r.get("geo_change_proxy") != ""]
    if len(measured) < 3:
        return
    measured = sorted(measured, key=lambda r: float(r["geo_change_proxy"]))
    picks = []
    for band, subset in (
        ("low", measured[: max(1, len(measured) // 3)]),
        ("mid", measured[len(measured) // 3 : 2 * len(measured) // 3]),
        ("high", measured[2 * len(measured) // 3 :]),
    ):
        rng = random.Random(0)
        pick = rng.choice(subset)
        picks.append((band, pick))
    fig, axes = plt.subplots(len(picks), 2, figsize=(6.5, 2.2 * len(picks)))
    if len(picks) == 1:
        axes = np.array([axes])
    for i, (band, r) in enumerate(picks):
        for j, ver in enumerate(("original", "lineart_model")):
            ax = axes[i, j]
            path = resolve(r["sample_id"], ver)
            if path:
                im = Image.open(path).convert("RGB")
                im.thumbnail((420, 320))
                ax.imshow(im)
            ax.set_title(f"{band} Δgeo={r['geo_change_proxy']} | {ver}\n{r['group']} {r['artwork_id'][:28]}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_p1_lineart_cases.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_p1_lineart_cases.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def e1_by_geo_strata(audit_rows):
    """Recompute Japan C paired Δ in low vs high geo-change artworks."""
    # map artwork_id → proxy for japan/west sides used in C
    proxy = {r["artwork_id"]: float(r["geo_change_proxy"]) for r in audit_rows if r.get("geo_change_proxy") != ""}
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    rows = [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]
    # build matched Japan C Q_acc
    pool = []
    for r in rows:
        if r.get("call_status") not in OK or r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
            continue
        if r.get("qc_status") != "core" or (r.get("label_contested") or "no") == "yes":
            continue
        # japan east
        er = r.get("left_region") if r.get("left_tradition") in ("east_asian", "east") else r.get("right_region")
        if er != "japan":
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        pool.append(r)
    by = defaultdict(dict)
    for r in pool:
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        key = (r["model"], r["pair_id"], r["language"], r["layout"])
        by[key][v] = r

    def art_ids(r):
        if r.get("left_tradition") in ("east_asian", "east"):
            return r.get("left_artwork_id") or r["left_id"], r.get("right_artwork_id") or r["right_id"]
        return r.get("right_artwork_id") or r["right_id"], r.get("left_artwork_id") or r["left_id"]

    deltas_by = {"low": [], "high": [], "all": []}
    # pair-level mean geo change = mean of japan+west artwork proxies
    pair_change = []
    for key, d in by.items():
        if "original" not in d or "lineart_model" not in d:
            continue
        o, l = d["original"], d["lineart_model"]
        ja, wa = art_ids(o)
        ch = []
        if ja in proxy:
            ch.append(proxy[ja])
        if wa in proxy:
            ch.append(proxy[wa])
        if not ch:
            continue
        g = float(np.mean(ch))
        ow = 1.0 if o.get("prefer_west") in (True, "True", "true", 1, "1") else 0.0
        lw = 1.0 if l.get("prefer_west") in (True, "True", "true", 1, "1") else 0.0
        delta = ow - lw
        pair_change.append((g, delta, key[1]))
        deltas_by["all"].append(delta)

    if not pair_change:
        return {}
    thr = float(np.median([g for g, _, _ in pair_change]))
    for g, delta, _ in pair_change:
        (deltas_by["low"] if g <= thr else deltas_by["high"]).append(delta)

    def pack(xs):
        return {"n": len(xs), "delta_mean": float(np.mean(xs)) if xs else float("nan"), "threshold_median_geo_change": thr}

    return {"low_geo_change": pack(deltas_by["low"]), "high_geo_change": pack(deltas_by["high"]), "all": pack(deltas_by["all"]), "median_threshold": thr}


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    lines = ["# P1.4 Lineart geometry audit (automatic proxies)", ""]
    syn = make_synthetic()
    lines += [
        "## Synthetic validation",
        f"- One-VP recovery ok: **{syn['one_vp_recovered']}** (measured vp=({syn['synth_one_vp'].get('vp_x')}, {syn['synth_one_vp'].get('vp_y')}), support={syn['synth_one_vp'].get('n_support')})",
        f"- Multi-VP status: {syn['synth_multi_vp'].get('vp_status')} support_frac={syn['synth_multi_vp'].get('support_frac')}",
        "",
    ]
    selected = select_artworks()
    lines.append(f"Selected artworks (1 sample each): {len(selected)} "
                 f"(japan={sum(1 for s in selected if s['group']=='japan')}, "
                 f"hybrid={sum(1 for s in selected if s['group']=='china_court_hybrid')}, "
                 f"west={sum(1 for s in selected if s['group']=='western')})")
    audit = audit_all(selected)
    fields = list(audit[0].keys()) if audit else []
    with (TAB / "p1_lineart_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(audit)
    case_sheet(audit)
    strata = e1_by_geo_strata(audit)
    (TAB / "p1_e1_by_geo_strata.json").write_text(json.dumps(strata, indent=2), encoding="utf-8")
    lines += ["", "## E1 Japan C paired Δ by geo-change stratum (pair median split)", ""]
    if strata:
        for k in ("low_geo_change", "high_geo_change", "all"):
            s = strata[k]
            lines.append(f"- {k}: Δ={s['delta_mean']:.3f} (n_matched_conditions={s['n']})")
        lines.append(f"- median geo_change threshold={strata['median_threshold']:.3f}")
    lines += [
        "",
        "Outputs: `tables/p1_lineart_audit.csv`, `figures/fig_p1_lineart_cases.png`, `tables/p1_e1_by_geo_strata.json`",
        "Note: VP/segment metrics are geometry *proxies*; uncertain cases flagged. `linear_one_point` labels are not re-derived here.",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
