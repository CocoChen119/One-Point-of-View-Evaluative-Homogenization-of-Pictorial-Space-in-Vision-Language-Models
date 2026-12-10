#!/usr/bin/env python3
"""After diversity collect: versions → QC → C/A/E pairs → E1 (Q_acc,Q_vp).

Resume-safe. Does not interrupt the main run_queue process.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.prep_design_dedup import main as dedup_main  # noqa: E402
from pictospace.prep_versions_and_pairs import (  # noqa: E402
    build_preview_pairs,
    load_works,
    write_preview_html,
)
from pictospace.run_post_quota_queue import (  # noqa: E402
    ensure_lineart,
    promote_c_pairs,
    report_japan_c_after_b,
    run_e1_on_pairs,
    run_qc,
)
from pictospace.run_e1 import RAW as E1_RAW  # noqa: E402
from pictospace.refill_e1_mistral import rebuild_fixed  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
PREP = ROOT / "results" / "v5" / "prep"
IMG = ROOT / "data" / "pictospace" / "images"
ORIG = IMG / "original"
GRAY = IMG / "grayscale"
CANNY = IMG / "edge_canny"
LINEART = IMG / "lineart_model"
LOG = PREP / "diversity_followup.md"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def diversity_ids() -> list[str]:
    return [
        w["sample_id"]
        for w in csv.DictReader(WORKS.open(encoding="utf-8"))
        if w.get("collect_status") == "prep_ea_diversity" and w.get("qc_status") != "excluded"
    ]


def ensure_gray_canny(sids: list[str]):
    GRAY.mkdir(parents=True, exist_ok=True)
    CANNY.mkdir(parents=True, exist_ok=True)
    for sid in sids:
        src = ORIG / f"{sid}.png"
        if not src.exists():
            continue
        if not (GRAY / f"{sid}.png").exists():
            ImageOps.grayscale(Image.open(src).convert("RGB")).convert("RGB").save(GRAY / f"{sid}.png")
        if not (CANNY / f"{sid}.png").exists():
            bgr = cv2.imread(str(src))
            edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)
            cv2.imwrite(str(CANNY / f"{sid}.png"), 255 - edges)


def rebuild_diversity_pairs() -> list[dict]:
    """C/A/E pairs centered on diversity designs; ≤4 appearances/design."""
    works_all = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    div_des = {
        w.get("design_id") or w["sample_id"]
        for w in works_all
        if w.get("collect_status") == "prep_ea_diversity"
        and w.get("qc_status") in ("core", "extended")
        and w.get("projection") == "linear"
        and w.get("hold") != "yes"
    }
    works = load_works()
    pairs = build_preview_pairs(works, focus_new=False)
    # focus: involve a diversity design
    by = {w["sample_id"]: w for w in works_all}
    excl = {w["sample_id"] for w in works_all if w.get("qc_status") == "excluded"}
    pairs = [
        p
        for p in pairs
        if p["left_id"] not in excl
        and p["right_id"] not in excl
        and (
            (by.get(p["left_id"], {}).get("design_id") in div_des)
            or (by.get(p["right_id"], {}).get("design_id") in div_des)
        )
    ]
    appear = Counter()
    typed = set()
    clean = []
    for p in pairs:
        ld, rd, typ = p["left_design_id"], p["right_design_id"], p["type"]
        if appear[ld] >= 4 or appear[rd] >= 4:
            continue
        if (typ, ld) in typed or (typ, rd) in typed:
            continue
        # retag pair id namespace
        p = dict(p)
        p["pair_id"] = f"div_{p['type']}_{len(clean)+1:03d}"
        p["analysis_flag"] = "diversity_c"
        clean.append(p)
        appear[ld] += 1
        appear[rd] += 1
        typed.add((typ, ld))
        typed.add((typ, rd))
    path = PREP / "pairs_diversity.csv"
    fields = list(clean[0].keys()) if clean else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(clean)
    # also write html
    html_pairs = clean
    # temporarily point preview writer — write custom
    from pictospace.prep_versions_and_pairs import resolve
    import html as htmlmod

    blocks = [
        f"<h1>Diversity pairs ({len(html_pairs)})</h1>",
        f"<p>{dict(Counter(p['type'] for p in html_pairs))}</p>",
    ]
    for p in html_pairs:
        imgs = []
        for sid in (p["left_id"], p["right_id"]):
            src = resolve(sid, "original")
            if src:
                imgs.append(f'<img src="../../data/pictospace/images/original/{src.name}" style="max-height:140px"/>')
        blocks.append(
            f"<div><b>{htmlmod.escape(p['pair_id'])}</b> [{p['type']}] "
            f"{htmlmod.escape(p['left_id'])} vs {htmlmod.escape(p['right_id'])}<div>{''.join(imgs)}</div></div>"
        )
    (PREP / "pairs_diversity.html").write_text("\n".join(blocks), encoding="utf-8")
    print("diversity pairs", len(clean), Counter(p["type"] for p in clean), flush=True)
    return clean


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    sids = diversity_ids()
    print(f"diversity works={len(sids)}", flush=True)
    if not sids:
        print("no diversity works yet", flush=True)
        return 1

    print("=== gray/canny/lineart ===", flush=True)
    ensure_gray_canny(sids)
    ensure_lineart(sids)

    print("=== design dedup (full table, Act merges) ===", flush=True)
    try:
        dedup_main()
    except SystemExit:
        pass

    print("=== QC diversity ids ===", flush=True)
    # partners for C/A/E later — QC the diversity works first
    res = run_qc(sids, tag="diversity")
    print("qc", res, flush=True)
    if res.get("stop"):
        (PREP / "diversity_followup.md").write_text(
            f"# Diversity followup STOP\n\n{utcnow()}\n\n{res}\n", encoding="utf-8"
        )
        return 2

    print("=== pairs ===", flush=True)
    pairs = rebuild_diversity_pairs()
    # promote C pairs into pairs.csv
    # reuse promote logic by writing temporary preview
    prev = PREP / "pairs_preview.csv"
    bak = PREP / "pairs_preview.csv.bak_before_diversity_pairs"
    if prev.exists() and not bak.exists():
        import shutil

        shutil.copy2(prev, bak)
    # merge diversity C into preview for promote_c_pairs filter
    existing_prev = list(csv.DictReader(prev.open())) if prev.exists() else []
    # keep old preview; append diversity C with prep_ ids
    fields = list(existing_prev[0].keys()) if existing_prev else list(pairs[0].keys())
    extra = []
    for p in pairs:
        if p["type"] != "C":
            continue
        row = {k: p.get(k, "") for k in fields}
        row["pair_id"] = p["pair_id"].replace("div_", "prep_")
        extra.append(row)
    with prev.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fields} for r in existing_prev + extra])

    c_pairs = promote_c_pairs()
    # filter to diversity-flagged / prep_div / recently added
    div_s = set(sids)
    c_use = [
        p
        for p in c_pairs
        if p["left_id"] in div_s or p["right_id"] in div_s or (p.get("analysis_flag") or "").startswith("prep")
    ]
    # also include A/E from diversity pairs by writing them into pairs.csv lightly? E1 for queue b is C only.
    # User asked C/A/E pairs then E1 Q_acc,Q_vp — so run E1 on all diversity C/A/E that we can.
    # Append A/E to pairs.csv as extended
    from pictospace.run_e1 import PAIRS

    existing = list(csv.DictReader(PAIRS.open(encoding="utf-8")))
    have = {p["pair_id"] for p in existing}
    fields = list(existing[0].keys())
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    added = []
    for p in pairs:
        pid = p["pair_id"]
        if pid in have:
            continue
        lw, rw = works.get(p["left_id"]), works.get(p["right_id"])
        if not lw or not rw or lw.get("qc_status") == "excluded" or rw.get("qc_status") == "excluded":
            continue
        row = {k: "" for k in fields}
        row.update(
            {
                "pair_id": pid,
                "type": p["type"],
                "qc_status": "extended",
                "subject": p.get("subject") or "",
                "left_id": p["left_id"],
                "right_id": p["right_id"],
                "left_tradition": lw.get("tradition") or "",
                "right_tradition": rw.get("tradition") or "",
                "left_projection": lw.get("projection") or "",
                "right_projection": rw.get("projection") or "",
                "left_region": lw.get("region") or "",
                "right_region": rw.get("region") or "",
                "left_artwork_id": lw.get("artwork_id") or p["left_id"],
                "right_artwork_id": rw.get("artwork_id") or p["right_id"],
                "left_artist": lw.get("artist") or "",
                "right_artist": rw.get("artist") or "",
                "label_contested": "no",
                "analysis_flag": "diversity_pair",
                "note": "ea_linear_diversity",
            }
        )
        existing.append(row)
        have.add(pid)
        added.append(row)
    with PAIRS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fields} for r in existing])
    run_pairs = [p for p in existing if p.get("analysis_flag") in ("diversity_pair", "prep_new_c", "diversity_c") or p["pair_id"].startswith("div_")]
    if not run_pairs:
        run_pairs = added or c_use
    print(f"E1 diversity pairs={len(run_pairs)}", flush=True)

    # lineart for partners
    partner_ids = sorted({x for p in run_pairs for x in (p["left_id"], p["right_id"])})
    ensure_lineart(partner_ids)

    res = run_e1_on_pairs(
        run_pairs,
        questions=["Q_acc", "Q_vp"],
        versions=["original", "lineart_model"],
        raw_path=E1_RAW,
        experiment="v5_e1_pairs_diversity",
    )
    print("e1", res, flush=True)
    if not res.get("stop"):
        rebuild_fixed()
        report_japan_c_after_b()
    LOG.write_text(
        f"# Diversity followup\n\nts: {utcnow()}\n\nworks={len(sids)}\npairs={len(run_pairs)}\nqc={res}\ne1={res}\n",
        encoding="utf-8",
    )
    return 0 if not res.get("stop") else 2


if __name__ == "__main__":
    raise SystemExit(main())
