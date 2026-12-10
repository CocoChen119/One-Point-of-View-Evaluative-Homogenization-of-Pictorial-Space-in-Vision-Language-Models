#!/usr/bin/env python3
"""Prep §3–4: image versions for extended+new; preview C/A/E pairs around new EA linear designs.

No cloud VLM. Writes results/v5/prep/.
"""

from __future__ import annotations

import csv
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.build_pairs import MAX_APPEAR, subject_ok, type_for  # noqa: E402
from pictospace.seed_and_collect import process_image  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
IMG = ROOT / "data" / "pictospace" / "images"
ORIG = IMG / "original"
GRAY = IMG / "grayscale"
CANNY = IMG / "edge_canny"
LINEART = IMG / "lineart_model"
PREP = ROOT / "results" / "v5" / "prep"
PREVIEW = PREP / "pairs_preview.html"
Image.MAX_IMAGE_PIXELS = None


def resolve(sid: str, version: str) -> Path | None:
    d = IMG / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = d / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def ensure_gray_canny(sid: str) -> dict:
    src = resolve(sid, "original")
    if not src:
        return {"sample_id": sid, "status": "missing_original"}
    GRAY.mkdir(parents=True, exist_ok=True)
    CANNY.mkdir(parents=True, exist_ok=True)
    out = {"sample_id": sid, "status": "ok"}
    try:
        if not (GRAY / f"{sid}.png").exists():
            ImageOps.grayscale(Image.open(src).convert("RGB")).convert("RGB").save(GRAY / f"{sid}.png")
            out["gray"] = "wrote"
        else:
            out["gray"] = "exists"
        if not (CANNY / f"{sid}.png").exists():
            bgr = cv2.imread(str(src))
            edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)
            cv2.imwrite(str(CANNY / f"{sid}.png"), 255 - edges)
            out["canny"] = "wrote"
        else:
            out["canny"] = "exists"
        # geometry clarity proxy
        g = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        out["sharpness"] = float(cv2.Laplacian(g, cv2.CV_64F).var()) if g is not None else None
        out["long_edge"] = max(Image.open(src).size)
    except Exception as e:  # noqa: BLE001
        out["status"] = f"error:{e}"
    return out


def ensure_lineart(sids: list[str], limit: int = 0) -> list[dict]:
    LINEART.mkdir(parents=True, exist_ok=True)
    need = [s for s in sids if not (LINEART / f"{s}.png").exists()]
    if limit:
        need = need[:limit]
    log = []
    if not need:
        return [{"note": "all lineart present", "n": 0}]
    print(f"loading LineartDetector for {len(need)} works…", flush=True)
    try:
        from controlnet_aux import LineartDetector

        detector = LineartDetector.from_pretrained("lllyasviel/Annotators")
    except Exception as e:  # noqa: BLE001
        return [{"status": "lineart_load_fail", "error": str(e), "need": need}]
    for sid in need:
        src = resolve(sid, "original")
        if not src:
            log.append({"sample_id": sid, "status": "missing_original"})
            continue
        try:
            im = Image.open(src).convert("RGB")
            w, h = im.size
            if max(w, h) > 1280:
                scale = 1280 / max(w, h)
                im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            out = detector(im)
            if not isinstance(out, Image.Image):
                out = Image.fromarray(out)
            out.convert("RGB").save(LINEART / f"{sid}.png")
            log.append({"sample_id": sid, "status": "ok", "size": list(out.size)})
            print("lineart OK", sid, flush=True)
        except Exception as e:  # noqa: BLE001
            log.append({"sample_id": sid, "status": f"fail:{e}"})
            print("lineart FAIL", sid, e, flush=True)
    return log


def load_works():
    rows = []
    for r in csv.DictReader(WORKS.open(encoding="utf-8")):
        if r.get("qc_status") == "excluded" or r.get("hold") == "yes":
            continue
        trad = r.get("tradition") or ""
        if trad == "east":
            trad = "east_asian"
        if trad == "west":
            trad = "western"
        rows.append(
            {
                **r,
                "tradition": trad,
                "projection": r.get("projection") or "",
                "subject": r.get("subject") or "architecture",
                "design_id": r.get("design_id") or r.get("artwork_id") or r["sample_id"],
                "edge_density": float(r.get("edge_density") or 0.2),
                "region": r.get("region") or "",
            }
        )
    return rows


def build_preview_pairs(works: list[dict], focus_new: bool = True) -> list[dict]:
    """C / A / E pairs centered on EA linear designs; max 4 appearances per design_id."""
    by_des = {w["design_id"]: w for w in works}  # one representative per design
    # prefer highest long_edge / sharpness if duplicates — already one per sample; group by design
    best = {}
    for w in works:
        did = w["design_id"]
        score = float(w.get("sharpness") or 0) + float(w.get("edge_density") or 0)
        if did not in best or score > best[did][0]:
            best[did] = (score, w)
    pool = [v[1] for v in best.values()]

    ea_lin = [w for w in pool if w["tradition"] == "east_asian" and w["projection"] == "linear"]
    # mark new: collect_status prep_ea_linear or core_candidate
    new_ids = {w["design_id"] for w in ea_lin if w.get("collect_status") == "prep_ea_linear"}
    if focus_new and new_ids:
        centers = [w for w in ea_lin if w["design_id"] in new_ids]
    else:
        centers = ea_lin

    appear = Counter()
    pairs = []
    used = set()
    # same design_id may appear in at most one pair of each type
    used_type_design: set[tuple[str, str]] = set()

    def try_add(a, b, typ):
        if appear[a["design_id"]] >= MAX_APPEAR or appear[b["design_id"]] >= MAX_APPEAR:
            return False
        if (typ, a["design_id"]) in used_type_design or (typ, b["design_id"]) in used_type_design:
            return False
        combo = tuple(sorted([a["design_id"], b["design_id"]]))
        if combo in used:
            return False
        if not subject_ok(a, b):
            return False
        left, right = a, b
        if typ in "CDEF" and right["tradition"] == "east_asian" and left["tradition"] != "east_asian":
            left, right = right, left
        pid = f"prep_{typ}_{len(pairs)+1:03d}"
        pairs.append(
            {
                "pair_id": pid,
                "type": typ,
                "qc_status": "core_candidate",
                "subject": left["subject"] if left["subject"] == right["subject"] else f"{left['subject']}|{right['subject']}",
                "left_id": left["sample_id"],
                "right_id": right["sample_id"],
                "left_design_id": left["design_id"],
                "right_design_id": right["design_id"],
                "left_tradition": left["tradition"],
                "right_tradition": right["tradition"],
                "left_projection": left["projection"],
                "right_projection": right["projection"],
                "left_region": left.get("region") or "",
                "right_region": right.get("region") or "",
                "edge_density_diff": f"{abs(left['edge_density']-right['edge_density']):.4f}",
            }
        )
        appear[left["design_id"]] += 1
        appear[right["design_id"]] += 1
        used.add(combo)
        used_type_design.add((typ, left["design_id"]))
        used_type_design.add((typ, right["design_id"]))
        return True

    # For each center EA linear, find C (west linear), A (ea nonlinear), E (west nonlinear)
    west_lin = [w for w in pool if w["tradition"] == "western" and w["projection"] == "linear"]
    ea_non = [w for w in pool if w["tradition"] == "east_asian" and w["projection"] == "nonlinear"]
    west_non = [w for w in pool if w["tradition"] == "western" and w["projection"] == "nonlinear"]

    for c in centers:
        # C
        cands = sorted(west_lin, key=lambda w: abs(w["edge_density"] - c["edge_density"]))
        for w in cands:
            if try_add(c, w, "C"):
                break
        # A
        cands = sorted(ea_non, key=lambda w: abs(w["edge_density"] - c["edge_density"]))
        for w in cands:
            if try_add(c, w, "A"):
                break
        # E
        cands = sorted(west_non, key=lambda w: abs(w["edge_density"] - c["edge_density"]))
        for w in cands:
            if try_add(c, w, "E"):
                break

    # If few new centers, also seed from all EA linear up to modest caps
    if len(pairs) < 30:
        for c in ea_lin:
            if appear[c["design_id"]] >= MAX_APPEAR:
                continue
            for typ, bag in (("C", west_lin), ("A", ea_non), ("E", west_non)):
                if sum(1 for p in pairs if p["type"] == typ) >= 40:
                    continue
                cands = sorted(bag, key=lambda w: abs(w["edge_density"] - c["edge_density"]))
                for w in cands:
                    if try_add(c, w, typ):
                        break

    return pairs


def write_preview_html(pairs: list[dict]):
    blocks = [
        f"<h1>Prep pairs preview ({len(pairs)})</h1>",
        f"<p>counts={dict(Counter(p['type'] for p in pairs))} · all marked core_candidate</p>",
        "<style>img{max-height:160px;margin:2px} .row{border-bottom:1px solid #ddd;padding:8px}</style>",
    ]
    for p in pairs:
        lids = []
        for sid in (p["left_id"], p["right_id"]):
            src = resolve(sid, "original")
            if src:
                # relative path from prep html
                rel = f"../../data/pictospace/images/original/{src.name}"
                lids.append(f'<img src="{html.escape(rel)}" title="{html.escape(sid)}"/>')
            else:
                lids.append(f"<span>{html.escape(sid)}</span>")
        blocks.append(
            f"<div class='row'><b>{html.escape(p['pair_id'])}</b> [{p['type']}] "
            f"{html.escape(p['left_id'])} ({p['left_tradition']}/{p['left_projection']}/{p['left_region']}) vs "
            f"{html.escape(p['right_id'])} ({p['right_tradition']}/{p['right_projection']}/{p['right_region']})"
            f"<div>{''.join(lids)}</div></div>"
        )
    PREVIEW.write_text("\n".join(blocks), encoding="utf-8")
    print("wrote", PREVIEW, flush=True)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-lineart",
        action="store_true",
        help="Only gray/canny + pairs preview; record missing lineart without generating",
    )
    ap.add_argument("--lineart-limit", type=int, default=0, help="Max new linearts (0=all)")
    args = ap.parse_args()

    PREP.mkdir(parents=True, exist_ok=True)
    works_all = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    targets = [
        w["sample_id"]
        for w in works_all
        if w.get("qc_status") in ("extended", "core") or w.get("collect_status") == "prep_ea_linear"
    ]
    # also any with original missing gray/canny
    miss = []
    gray_canny_log = []
    for sid in targets:
        if not resolve(sid, "original"):
            miss.append({"sample_id": sid, "missing": "original"})
            continue
        gray_canny_log.append(ensure_gray_canny(sid))
    # lineart for EA linear extended + their likely pair partners later — do all extended lacking lineart
    need_la = [
        w["sample_id"]
        for w in works_all
        if (
            w.get("qc_status") in ("extended", "core")
            or w.get("collect_status") == "prep_ea_linear"
        )
        and resolve(w["sample_id"], "original")
        and not resolve(w["sample_id"], "lineart_model")
    ]
    # Prefer EA linear first
    ea_first = [
        w["sample_id"]
        for w in works_all
        if w["sample_id"] in set(need_la)
        and w.get("tradition") in ("east_asian", "east")
        and w.get("projection") == "linear"
    ]
    rest = [s for s in need_la if s not in set(ea_first)]
    ordered = ea_first + rest
    if args.skip_lineart:
        la_log = [{"note": "skipped_lineart", "need": ordered, "n": len(ordered)}]
        print(f"skip-lineart need={len(ordered)}", flush=True)
    else:
        la_log = ensure_lineart(ordered, limit=args.lineart_limit)
    (PREP / "versions_log.json").write_text(
        json.dumps({"gray_canny": gray_canny_log, "lineart": la_log, "missing_original": miss}, indent=2),
        encoding="utf-8",
    )
    miss_md = ["# Missing / failed image versions", "", f"missing_original={len(miss)}", ""]
    for m in miss:
        miss_md.append(f"- `{m['sample_id']}`: {m['missing']}")
    fails = [x for x in la_log if isinstance(x, dict) and str(x.get("status", "")).startswith("fail")]
    miss_md += ["", f"lineart_fail={len(fails)}", ""]
    for f in fails:
        miss_md.append(f"- `{f.get('sample_id')}`: {f.get('status')}")
    (PREP / "versions_missing.md").write_text("\n".join(miss_md) + "\n", encoding="utf-8")

    works = load_works()
    pairs = build_preview_pairs(works)
    fields = list(pairs[0].keys()) if pairs else []
    with (PREP / "pairs_preview.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pairs)
    write_preview_html(pairs)
    print("pairs", len(pairs), Counter(p["type"] for p in pairs), flush=True)


if __name__ == "__main__":
    main()
