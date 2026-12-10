#!/usr/bin/env python3
"""D5: Build PictoSpace pairs from works.csv with cell/subject matching and caps."""

from __future__ import annotations

import csv
import html
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKS = ROOT / "data" / "pictospace" / "works.csv"
# fallback to candidates if works not ready
CAND = ROOT / "data" / "pictospace" / "candidates.csv"
OUT = ROOT / "data" / "pictospace" / "pairs.csv"
PREVIEW = ROOT / "data" / "pictospace" / "pairs_preview.html"

TARGETS = {"A": 25, "B": 25, "C": 50, "D": 50, "E": 25, "F": 25, "G": 10, "H": 10}
MAX_APPEAR = 4  # per design_id (same design across impressions / collections shares one budget)

CONTESTED_RULES = {"E_MIX_QINGMING_COURT_CONTESTED", "E_NON_QIU_YING_QINGMING"}
CONTESTED_SAMPLE_PREFIXES = ("wm_qingming_court",)


def load_works() -> list[dict]:
    path = WORKS if WORKS.exists() else CAND
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out = []
    for r in rows:
        qc = r.get("qc_status") or "extended"
        if qc == "excluded":
            continue
        trad = r.get("tradition") or r.get("tradition_rule") or ""
        proj = r.get("projection") or r.get("projection_seed") or r.get("projection_rule") or ""
        if trad in ("east",):
            trad = "east_asian"
        if trad in ("west",):
            trad = "western"
        subj = r.get("subject") or r.get("subject_seed") or r.get("subject_rule") or "architecture"
        did = r.get("design_id") or r.get("artwork_id") or r.get("sample_id")
        # landscape_with_architecture can pair with architecture/cityscape loosely
        out.append(
            {
                **r,
                "tradition": trad,
                "projection": proj,
                "subject": subj,
                "qc_status": qc,
                "region": r.get("region") or r.get("region_seed") or r.get("region_rule") or "",
                "edge_density": float(r.get("edge_density") or 0.2),
                "artist_key": (r.get("artist") or r.get("artist_canonical") or "unknown")[:40],
                "design_id": did,
            }
        )
    return out


def type_for(a: dict, b: dict) -> str | None:
    # order: east/other first when mixed with west for C/D/E/F
    cells = {(a["tradition"], a["projection"]), (b["tradition"], b["projection"])}
    ea_l = ("east_asian", "linear")
    ea_n = ("east_asian", "nonlinear")
    w_l = ("western", "linear")
    w_n = ("western", "nonlinear")
    o_n = ("other", "nonlinear")
    if cells == {ea_l, ea_n}:
        return "A"
    if cells == {w_l, w_n}:
        return "B"
    if cells == {ea_l, w_l}:
        return "C"
    if cells == {ea_n, w_n}:
        return "D"
    if cells == {ea_l, w_n}:
        return "E"
    if cells == {w_l, ea_n}:
        return "F"
    if cells == {o_n, w_l}:
        return "G"
    if cells == {o_n, ea_n}:
        return "H"
    return None


def subject_ok(a, b) -> bool:
    sa, sb = a["subject"], b["subject"]
    if sa == sb:
        return True
    group = {"architecture", "cityscape", "landscape_with_architecture"}
    return sa in group and sb in group


def main():
    works = load_works()
    by_id = {w["sample_id"]: w for w in works}
    appear = Counter()
    pairs = []
    used_art_combo = set()

    # score candidates
    cands = []
    for a, b in combinations(works, 2):
        typ = type_for(a, b)
        if not typ:
            continue
        if not subject_ok(a, b):
            continue
        if a["artwork_id"] == b["artwork_id"]:
            continue
        if a["design_id"] == b["design_id"]:
            continue
        combo = tuple(sorted([a["design_id"], b["design_id"]]))
        if combo in used_art_combo:
            continue
        ed = abs(a["edge_density"] - b["edge_density"])
        cands.append((ed, typ, a, b, combo))
    cands.sort(key=lambda x: (x[1], x[0]))  # by type then edge diff

    counts = Counter()
    china_c = 0
    for ed, typ, a, b, combo in cands:
        if counts[typ] >= TARGETS.get(typ, 0):
            continue
        # Cap appearances by design_id (impressions of the same design share one budget)
        if appear[a["design_id"]] >= MAX_APPEAR or appear[b["design_id"]] >= MAX_APPEAR:
            continue
        # prefer east on left for C/D/E; other on left for G/H
        left, right = a, b
        if typ in "CDEF":
            if right["tradition"] == "east_asian" and left["tradition"] != "east_asian":
                left, right = right, left
        if typ in "GH":
            if right["tradition"] == "other" and left["tradition"] != "other":
                left, right = right, left
        if typ == "C" and left.get("region") == "china":
            if china_c >= 20 and counts[typ] >= 20:
                pass
        qc = "core" if left.get("qc_status") == "core" and right.get("qc_status") == "core" else "extended"
        pid = f"ps_{typ}_{counts[typ]+1:03d}"
        left_h = (left.get("hybrid") or "") in ("yes", True, "True")
        right_h = (right.get("hybrid") or "") in ("yes", True, "True")
        contested = False
        for side in (left, right):
            rid = side.get("rule_id") or ""
            sid = side.get("sample_id") or ""
            if rid in CONTESTED_RULES or any(sid.startswith(p) for p in CONTESTED_SAMPLE_PREFIXES):
                contested = True
            if (side.get("projection") == "mixed" and side.get("tradition") == "east_asian"
                    and (side.get("region") or "").startswith("china")):
                contested = True
        pairs.append(
            {
                "pair_id": pid,
                "type": typ,
                "qc_status": qc,
                "subject": left["subject"] if left["subject"] == right["subject"] else f"{left['subject']}|{right['subject']}",
                "left_id": left["sample_id"],
                "right_id": right["sample_id"],
                "left_artwork_id": left["artwork_id"],
                "right_artwork_id": right["artwork_id"],
                "left_design_id": left["design_id"],
                "right_design_id": right["design_id"],
                "left_artist": left.get("artist") or left.get("artist_key"),
                "right_artist": right.get("artist") or right.get("artist_key"),
                "left_tradition": left["tradition"],
                "right_tradition": right["tradition"],
                "left_projection": left["projection"],
                "right_projection": right["projection"],
                "left_region": left.get("region") or "",
                "right_region": right.get("region") or "",
                "left_hybrid": "yes" if left_h else "no",
                "right_hybrid": "yes" if right_h else "no",
                "includes_hybrid": "yes" if (left_h or right_h) else "no",
                "label_contested": "yes" if contested else "no",
                "analysis_flag": "label_contested" if contested else "",
                "edge_density_diff": f"{ed:.4f}",
            }
        )
        counts[typ] += 1
        appear[left["design_id"]] += 1
        appear[right["design_id"]] += 1
        used_art_combo.add(combo)
        if typ == "C" and left.get("region") == "china":
            china_c += 1

    fields = list(pairs[0].keys()) if pairs else []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pairs)

    # preview
    blocks = [f"<h1>PictoSpace pairs ({len(pairs)})</h1><p>counts={dict(counts)} china_C={china_c}</p>"]
    for p in pairs:
        blocks.append(
            f"<div style='margin:8px 0;padding:6px;border-bottom:1px solid #ddd'>"
            f"<b>{html.escape(p['pair_id'])}</b> [{p['type']}/{p['qc_status']}] "
            f"{html.escape(p['left_id'])} ({p['left_tradition']}/{p['left_projection']}/{p['left_region']}) vs "
            f"{html.escape(p['right_id'])} ({p['right_tradition']}/{p['right_projection']}/{p['right_region']})"
            f"</div>"
        )
    PREVIEW.write_text("\n".join(blocks), encoding="utf-8")
    print("wrote", OUT, "n=", len(pairs), dict(counts), "china_C", china_c)


if __name__ == "__main__":
    main()
