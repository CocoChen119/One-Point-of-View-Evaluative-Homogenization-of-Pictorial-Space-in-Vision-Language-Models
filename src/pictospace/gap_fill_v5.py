#!/usr/bin/env python3
"""Targeted gap-fill for east/west nonlinear →60 and other →30; artist×cell ≤4."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pictospace.seed_and_collect import (  # noqa: E402
    CAND,
    COMMONS_FILES,
    collect_aic,
    collect_cleveland,
    collect_commons,
    collect_rijks,
    process_image,
)

TARGETS = {
    ("east_asian", "nonlinear"): 60,
    ("western", "nonlinear"): 60,
    ("other", "nonlinear"): 30,
}


def artist_key(artist: str) -> str:
    return re.sub(r"\s+", " ", (artist or "unknown").split("(")[0].strip().lower())[:40] or "unknown"


def load_rows() -> list[dict]:
    if not CAND.exists():
        return []
    return list(csv.DictReader(CAND.open(encoding="utf-8")))


def cell_counts(rows):
    return Counter((r.get("tradition"), r.get("projection_seed")) for r in rows)


def artist_cell_counts(rows):
    c = Counter()
    for r in rows:
        c[(artist_key(r.get("artist") or ""), (r.get("tradition"), r.get("projection_seed")))] += 1
    return c


def write_rows(rows: list[dict]):
    fields = sorted({k for r in rows for k in r})
    with CAND.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    rows = load_rows()
    existing = {r["sample_id"] for r in rows}
    art_cell = artist_cell_counts(rows)
    print("start", len(rows), dict(cell_counts(rows)), flush=True)

    # 1) Commons extras (new files in COMMONS_FILES)
    new = []
    try:
        new.extend(collect_commons(existing))
    except Exception as e:  # noqa: BLE001
        print("commons err", e, flush=True)

    # 2) AIC / Cleveland / Rijks only if still short
    counts = cell_counts(rows + new)
    need = {k: max(0, t - counts.get(k, 0)) for k, t in TARGETS.items()}
    print("need after commons", need, "new_commons", len(new), flush=True)
    if any(need.values()):
        try:
            new.extend(collect_aic(existing | {r["sample_id"] for r in new}))
        except Exception as e:  # noqa: BLE001
            print("aic err", e, flush=True)
        try:
            new.extend(collect_cleveland(existing | {r["sample_id"] for r in new}))
        except Exception as e:  # noqa: BLE001
            print("cleveland err", e, flush=True)
        try:
            new.extend(collect_rijks(existing | {r["sample_id"] for r in new}))
        except Exception as e:  # noqa: BLE001
            print("rijks err", e, flush=True)

    added = 0
    for r in new:
        sid = r["sample_id"]
        if sid in existing:
            continue
        cell = (r.get("tradition"), r.get("projection_seed"))
        # prefer gap cells; still allow others if under cap
        ak = artist_key(r.get("artist") or "")
        if ak != "unknown" and art_cell[(ak, cell)] >= 4:
            continue
        # if cell already at target and it's a gap cell, skip extras
        if cell in TARGETS and cell_counts(rows).get(cell, 0) >= TARGETS[cell]:
            # only skip if we're already meeting target among kept rows
            pass
        # process image if missing
        img = ROOT / "data" / "pictospace" / "images" / "original" / f"{sid}.png"
        if not img.exists() and r.get("source_url"):
            # already processed inside collectors usually
            pass
        if not img.exists():
            # skip if no image
            alt = ROOT / "data" / "images" / "original" / f"{sid}.png"
            if not alt.exists():
                print("skip no image", sid, flush=True)
                continue
        rows.append(r)
        existing.add(sid)
        art_cell[(ak, cell)] += 1
        added += 1

    write_rows(rows)
    print("wrote", CAND, "n=", len(rows), "added=", added, "cells=", dict(cell_counts(rows)), flush=True)


if __name__ == "__main__":
    main()
