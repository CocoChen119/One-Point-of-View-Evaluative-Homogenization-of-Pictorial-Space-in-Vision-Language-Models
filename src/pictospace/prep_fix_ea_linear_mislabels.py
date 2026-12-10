#!/usr/bin/env python3
"""Emergency cleanup of prep_ea_linear mislabels (actor portraits / weak theater).

Does not call cloud VLMs. Safe to run while mistral refill is in progress.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.vp_check import convergence_score  # noqa: E402
from pictospace.prep_versions_and_pairs import build_preview_pairs, load_works, write_preview_html  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
PREP = ROOT / "results" / "v5" / "prep"
THUMB = PREP / "thumbs"
LOG = PREP / "ea_linear_mislabel_fix.md"

ACTOR_EXCLUDE = [
    "cleveland_153864",
    "cleveland_136933",
    "cleveland_111676",
    "cleveland_111675",
    "cleveland_152513",
    "cleveland_148816",
    "cleveland_148817",
    "cleveland_148818",
    "cleveland_148819",
]
BORDERLINE = ["cleveland_152471", "cleveland_123183"]
REASON_ACTOR = "actor_portrait_no_spatial_structure"
REASON_WEAK = "theater_without_strong_convergence"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def japan_linear_vp_median(works: list[dict]) -> tuple[float, int]:
    vals = []
    for w in works:
        if w.get("collect_status") == "prep_ea_linear":
            continue
        if w.get("tradition") not in ("east_asian", "east"):
            continue
        if w.get("projection") != "linear":
            continue
        if w.get("qc_status") not in ("core", "extended"):
            continue
        if (w.get("region") or "").lower() != "japan":
            continue
        try:
            v = float(w.get("vp_score_geo") or "nan")
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    if not vals:
        return 0.5, 0
    return float(statistics.median(vals)), len(vals)


def exclude_row(w: dict, reason: str) -> dict:
    w = dict(w)
    w["projection"] = "not_applicable"
    w["qc_status"] = "excluded"
    w["system"] = "unclear"
    w["label_basis"] = reason
    w["exclusion_reason"] = reason
    # keep collect_status for audit trail
    return w


def make_thumb(sid: str) -> Path | None:
    src = ORIG / f"{sid}.png"
    if not src.exists():
        return None
    THUMB.mkdir(parents=True, exist_ok=True)
    dest = THUMB / f"{sid}.jpg"
    im = Image.open(src).convert("RGB")
    im.thumbnail((512, 512))
    im.save(dest, quality=85)
    return dest


def write_ea_linear_new(kept: list[dict], excluded: list[dict], median: float, median_n: int):
    md = [
        "# East Asian linear collection (prep) — after mislabel cleanup",
        "",
        f"Generated: {utcnow()}",
        "",
        f"Kept prep_ea_linear designs still labeled linear: **{len(kept)}**.",
        f"Excluded in this cleanup: **{len(excluded)}**.",
        f"Japan linear (pre-existing) vp_score median gate: **{median:.4f}** (n={median_n}).",
        "",
        "## Kept",
        "",
        "| sample_id | artist | title | region | subject | label_basis | vp_score_geo |",
        "|---|---|---|---|---|---|---:|",
    ]
    for r in kept:
        md.append(
            f"| `{r['sample_id']}` | {(r.get('artist') or '')[:40]} | {(r.get('title') or '')[:55]} | "
            f"{r.get('region')} | {r.get('subject')} | {r.get('label_basis')} | {r.get('vp_score_geo') or ''} |"
        )
    md += [
        "",
        "## Excluded",
        "",
        "| sample_id | reason | title |",
        "|---|---|---|",
    ]
    for r in excluded:
        md.append(
            f"| `{r['sample_id']}` | {r.get('exclusion_reason') or r.get('label_basis')} | "
            f"{(r.get('title') or '')[:60]} |"
        )
    (PREP / "ea_linear_new.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (PREP / "ea_linear_new.json").write_text(
        json.dumps(
            {
                "kept": kept,
                "excluded": excluded,
                "vp_median_gate": median,
                "vp_median_n": median_n,
                "ts": utcnow(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def rebuild_pairs():
    PREP.mkdir(parents=True, exist_ok=True)
    bak_csv = PREP / "pairs_preview.csv.bak_before_mislabel_fix"
    bak_html = PREP / "pairs_preview.html.bak_before_mislabel_fix"
    csv_path = PREP / "pairs_preview.csv"
    html_path = PREP / "pairs_preview.html"
    if csv_path.exists() and not bak_csv.exists():
        shutil.copy2(csv_path, bak_csv)
    if html_path.exists() and not bak_html.exists():
        shutil.copy2(html_path, bak_html)

    works = load_works()  # skips excluded/hold
    pairs = build_preview_pairs(works)
    all_works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    excl = {w["sample_id"] for w in all_works if w.get("qc_status") == "excluded"}
    excl |= set(ACTOR_EXCLUDE) | {"cleveland_123183"}
    kept_new = {
        w["sample_id"]
        for w in all_works
        if w.get("collect_status") == "prep_ea_linear"
        and w.get("qc_status") != "excluded"
        and w.get("projection") == "linear"
        and w.get("hold") != "yes"
    }
    # Keep only pairs that involve a remaining new EA-linear design; drop excluded ids.
    pairs = [
        p
        for p in pairs
        if p["left_id"] not in excl
        and p["right_id"] not in excl
        and (p["left_id"] in kept_new or p["right_id"] in kept_new)
    ]

    fields = list(pairs[0].keys()) if pairs else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pairs)
    write_preview_html(pairs)
    print("pairs", len(pairs), Counter(p["type"] for p in pairs), flush=True)
    return pairs


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    fields = list(works[0].keys()) if works else []
    for col in ("exclusion_reason",):
        if col not in fields:
            fields.append(col)

    median, median_n = japan_linear_vp_median(works)
    by_id = {w["sample_id"]: w for w in works}
    excluded_rows: list[dict] = []
    borderline_log = []

    # thumbs + vp gate for borderline
    for sid in BORDERLINE:
        thumb = make_thumb(sid)
        w = by_id.get(sid)
        if not w:
            borderline_log.append({"sample_id": sid, "status": "missing_work"})
            continue
        src = ORIG / f"{sid}.png"
        geo = convergence_score(str(src)) if src.exists() else {}
        vp = float(geo.get("vp_score") or 0)
        keep = vp > median
        rec = {
            "sample_id": sid,
            "vp_score": round(vp, 4),
            "median_gate": round(median, 4),
            "keep_linear": keep,
            "thumb": str(thumb) if thumb else "",
            "title": w.get("title") or "",
        }
        borderline_log.append(rec)
        w["vp_score_geo"] = str(vp)
        if keep:
            w["label_basis"] = (w.get("label_basis") or "") + f"|vp_gate_pass:{vp:.3f}>{median:.3f}"
            by_id[sid] = w
        else:
            ew = exclude_row(w, REASON_WEAK)
            ew["vp_score_geo"] = str(vp)
            by_id[sid] = ew
            excluded_rows.append(ew)
        print("borderline", rec, flush=True)

    for sid in ACTOR_EXCLUDE:
        w = by_id.get(sid)
        if not w:
            continue
        if w.get("qc_status") == "excluded" and w.get("projection") == "not_applicable":
            excluded_rows.append(w)
            continue
        ew = exclude_row(w, REASON_ACTOR)
        by_id[sid] = ew
        excluded_rows.append(ew)
        print("exclude_actor", sid, flush=True)

    # rewrite works.csv
    out_rows = []
    for w in works:
        nw = by_id.get(w["sample_id"], w)
        out_rows.append({k: nw.get(k, "") for k in fields})
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out_rows)

    kept = [
        w
        for w in out_rows
        if w.get("collect_status") == "prep_ea_linear"
        and w.get("qc_status") != "excluded"
        and w.get("projection") == "linear"
    ]
    # de-dup excluded list by id
    excl_by = {w["sample_id"]: w for w in excluded_rows}
    excluded_rows = list(excl_by.values())
    write_ea_linear_new(kept, excluded_rows, median, median_n)
    pairs = rebuild_pairs()

    log = [
        "# EA linear mislabel fix",
        "",
        f"ts: {utcnow()}",
        f"vp median gate (pre-existing Japan linear): {median:.4f} (n={median_n})",
        "",
        "## Borderline",
        "",
        "```json",
        json.dumps(borderline_log, indent=2, ensure_ascii=False),
        "```",
        "",
        f"## Summary",
        "",
        f"- Actor portrait exclusions: **{len(ACTOR_EXCLUDE)}**",
        f"- Weak-theater exclusions: **{sum(1 for r in borderline_log if r.get('keep_linear') is False)}**",
        f"- Kept prep_ea_linear designs: **{len(kept)}**",
        f"- Preview pairs after rebuild: **{len(pairs)}** {dict(Counter(p['type'] for p in pairs))}",
        "",
        "Thumbs: `results/v5/prep/thumbs/`",
        "Backups: `pairs_preview.csv.bak_before_mislabel_fix`",
        "",
    ]
    LOG.write_text("\n".join(log), encoding="utf-8")
    print(f"kept={len(kept)} excluded={len(excluded_rows)} pairs={len(pairs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
