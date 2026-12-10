#!/usr/bin/env python3
"""Ingest new diverse candidates → extended works + diversified pairs + lineart targets list."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.label_and_qc import apply_metadata_rules  # noqa: E402
from pictospace.seed_and_collect import ORIG  # noqa: E402

CAND = ROOT / "data" / "pictospace" / "candidates.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
LA = ROOT / "data" / "pictospace" / "images" / "lineart_model"

ACTOR_JUNK = re.compile(
    r"^(The Actor|The Actors)\b|Entrance Hall|French Hall|New Hampshire|Bathroom|Boudoir",
    re.I,
)
SPATIAL_OK = re.compile(
    r"palace|temple|mosque|church|city|bridge|street|interior|architecture|pavilion|"
    r"castle|fort|tower|babel|hours|miniature|icon|mosaic|vedut|market|canal|pantheon|"
    r"haarlem|amsterdam|dresden|landscape|mountain|handscroll|perspective|uki|gate|"
    r"courtyard|plaza|square|room|hall|view of|prison|carceri",
    re.I,
)


def load_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def write_csv(path: Path, rows: list[dict]):
    fields = sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def ingest_works():
    cand = load_csv(CAND)
    works = load_csv(WORKS)
    have = {w["sample_id"] for w in works}
    wfields = sorted({k for w in works for k in w}) if works else []
    new = []
    for r in cand:
        if r["sample_id"] in have:
            continue
        title = r.get("title") or ""
        if ACTOR_JUNK.search(title):
            continue
        if not SPATIAL_OK.search(title) and r.get("collect_status") not in (
            "downloaded_diverse",
            "downloaded_expand",
            "downloaded_expand_readmit",
        ):
            continue
        if not (ORIG / f"{r['sample_id']}.png").exists():
            continue
        labeled = apply_metadata_rules(dict(r))
        wr = {k: "" for k in wfields}
        wr.update(
            {
                "sample_id": r["sample_id"],
                "artwork_id": r.get("artwork_id") or r["sample_id"],
                "title": title,
                "artist": r.get("artist") or "",
                "date": r.get("date") or "",
                "source": r.get("source") or "",
                "source_url": r.get("source_url") or "",
                "license": r.get("license") or "",
                "tradition": labeled.get("tradition") or r.get("tradition") or "",
                "projection": labeled.get("projection") or r.get("projection_seed") or "",
                "system": labeled.get("system") or "",
                "subject": labeled.get("subject") or r.get("subject_seed") or "",
                "region": labeled.get("region") or r.get("region_seed") or "",
                "qc_status": "extended",
                "label_rule": labeled.get("rule_id") or "diverse_meta",
                "label_basis": labeled.get("basis") or "metadata_diverse_pending_vlm",
                "projection_source": "metadata",
                "collect_status": r.get("collect_status") or "",
            }
        )
        for k in ("edge_density", "sharpness", "saturation", "width", "height"):
            if k in wfields and r.get(k):
                wr[k] = r[k]
        new.append(wr)
        have.add(r["sample_id"])
    all_w = works + new
    write_csv(WORKS, all_w)
    print(f"works {len(works)}→{len(all_w)} (+{len(new)})", flush=True)
    print(
        "cells",
        Counter((w.get("tradition"), w.get("projection"), w.get("region")) for w in all_w if w.get("qc_status") != "excluded").most_common(18),
        flush=True,
    )
    return all_w


def need_lineart(works: list[dict]) -> list[str]:
    out = []
    for w in works:
        if w.get("qc_status") == "excluded":
            continue
        sid = w["sample_id"]
        if not (ORIG / f"{sid}.png").exists():
            continue
        if not (LA / f"{sid}.png").exists():
            out.append(sid)
    return out


def _cap_ok(used: Counter, aid: str, cap: int) -> bool:
    return used[aid] < cap


def add_diverse_pairs(works_list: list[dict], max_new: int = 80):
    works = {w["sample_id"]: w for w in works_list}
    pairs = load_csv(PAIRS)
    used = Counter()
    combos = set()
    for p in pairs:
        ids = []
        for side in ("left", "right"):
            w = works.get(p[f"{side}_id"])
            aid = (w.get("artwork_id") if w else None) or p[f"{side}_id"]
            used[aid] += 1
            ids.append(aid)
        combos.add(tuple(sorted(ids)))
    existing = {p["pair_id"] for p in pairs}

    def pool(trad, proj, regions=None, qc=("core", "extended")):
        out = []
        for w in works_list:
            if w.get("qc_status") not in qc:
                continue
            if w.get("tradition") not in trad:
                continue
            if w.get("projection") != proj:
                continue
            if regions and w.get("region") not in regions:
                continue
            if not (ORIG / f"{w['sample_id']}.png").exists():
                continue
            out.append(w)
        return out

    specs = [
        # type, left pool, right pool, label fields
        ("A", pool(("east_asian", "east"), "linear"), pool(("east_asian", "east"), "nonlinear")),
        ("B", pool(("western", "west"), "linear"), pool(("western", "west"), "nonlinear")),
        ("C", pool(("east_asian", "east"), "linear"), pool(("western", "west"), "linear")),
        ("D", pool(("east_asian", "east"), "nonlinear"), pool(("western", "west"), "nonlinear")),
        ("E", pool(("east_asian", "east"), "linear"), pool(("western", "west"), "nonlinear")),
        ("F", pool(("western", "west"), "linear"), pool(("east_asian", "east"), "nonlinear")),
        ("G", pool(("other",), "nonlinear"), pool(("western", "west"), "linear")),
        ("H", pool(("other",), "nonlinear"), pool(("east_asian", "east"), "nonlinear")),
    ]

    new = []
    idx = {t: 1 for t, *_ in specs}
    for t in idx:
        while f"ps_{t}_div_{idx[t]:03d}" in existing:
            idx[t] += 1

    CAP = 6
    for typ, lefts, rights in specs:
        # prefer less-used artworks
        lefts = sorted(lefts, key=lambda w: used[w.get("artwork_id") or w["sample_id"]])
        rights = sorted(rights, key=lambda w: used[w.get("artwork_id") or w["sample_id"]])
        added_t = 0
        for a in lefts:
            if added_t >= max(8, max_new // 8):
                break
            a_aid = a.get("artwork_id") or a["sample_id"]
            if not _cap_ok(used, a_aid, CAP):
                continue
            for b in rights:
                if not _cap_ok(used, a_aid, CAP):
                    break
                b_aid = b.get("artwork_id") or b["sample_id"]
                if a_aid == b_aid or not _cap_ok(used, b_aid, CAP):
                    continue
                key = tuple(sorted([a_aid, b_aid]))
                if key in combos:
                    continue
                # soft subject match
                sa, sb = a.get("subject") or "", b.get("subject") or ""
                group = {"architecture", "cityscape", "landscape_with_architecture", "interior"}
                if sa and sb and sa != sb and not (sa in group and sb in group):
                    continue
                pid = f"ps_{typ}_div_{idx[typ]:03d}"
                # order: for C/D/E put east on left; for F west left; G other left; H other left; A east lin left; B west lin left
                left, right = a, b
                row = {k: "" for k in (pairs[0].keys() if pairs else [])}
                row.update(
                    {
                        "pair_id": pid,
                        "type": typ,
                        "qc_status": "extended",
                        "left_id": left["sample_id"],
                        "right_id": right["sample_id"],
                        "left_artwork_id": a_aid,
                        "right_artwork_id": b_aid,
                        "left_tradition": left.get("tradition") or "",
                        "right_tradition": right.get("tradition") or "",
                        "left_projection": left.get("projection") or "",
                        "right_projection": right.get("projection") or "",
                        "left_region": left.get("region") or "",
                        "right_region": right.get("region") or "",
                        "label_contested": "no",
                        "note": "diverse_expand_pending_vlm_qc",
                    }
                )
                new.append(row)
                combos.add(key)
                used[a_aid] += 1
                used[b_aid] += 1
                existing.add(pid)
                idx[typ] += 1
                added_t += 1
                print("+", pid, left["sample_id"], right["sample_id"], flush=True)
                if len(new) >= max_new:
                    break
            if len(new) >= max_new:
                break
        if len(new) >= max_new:
            break

    fields = sorted({k for r in pairs + new for k in r})
    out = [{k: r.get(k, "") for k in fields} for r in pairs + new]
    write_csv(PAIRS, out)
    print(
        f"pairs {len(pairs)}→{len(out)} (+{len(new)}) types={Counter(p['type'] for p in out)}",
        flush=True,
    )
    return new


def main():
    works = ingest_works()
    need = need_lineart(works)
    print(f"need_lineart={len(need)}", flush=True)
    (ROOT / "results" / "v5" / "tables").mkdir(parents=True, exist_ok=True)
    with (ROOT / "results" / "v5" / "tables" / "diverse_need_lineart.txt").open("w") as f:
        f.write("\n".join(need) + ("\n" if need else ""))
    add_diverse_pairs(works, max_new=96)


if __name__ == "__main__":
    main()
