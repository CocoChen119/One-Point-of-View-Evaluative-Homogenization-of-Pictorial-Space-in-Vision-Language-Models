#!/usr/bin/env python3
"""Shared pair side-metadata helpers for E1–E10 runners.

Always derive left_*/right_* from the sample_ids actually shown in the collage
(layout-aware), never from the canonical pair CSV orientation alone.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKS = ROOT / "data" / "pictospace" / "works.csv"


def load_works_meta(path: Path | None = None) -> dict[str, dict]:
    p = path or WORKS
    return {r["sample_id"]: r for r in csv.DictReader(p.open(encoding="utf-8"))}


def is_west(trad: str) -> bool:
    return trad in ("western", "west")


def is_east(trad: str) -> bool:
    return trad in ("east_asian", "east")


def side_fields(works: dict[str, dict], sid: str) -> dict:
    w = works.get(sid) or {}
    proj = w.get("projection") or ""
    if not proj:
        raise AssertionError(f"works missing projection for sample_id={sid}")
    return {
        "tradition": w.get("tradition") or "",
        "projection": proj,
        "region": w.get("region") or "",
        "hybrid": "yes" if str(w.get("hybrid") or "").lower() in ("yes", "true", "1") else "no",
        "artwork_id": w.get("artwork_id") or sid,
    }


def annotate_sides(rec: dict, works: dict[str, dict], left_id: str, right_id: str) -> dict:
    """Set left_*/right_* from works[left_id]/works[right_id] and assert consistency."""
    Lm, Rm = side_fields(works, left_id), side_fields(works, right_id)
    rec = dict(rec)
    rec["left_id"] = left_id
    rec["right_id"] = right_id
    rec["left_tradition"] = Lm["tradition"]
    rec["right_tradition"] = Rm["tradition"]
    rec["left_projection"] = Lm["projection"]
    rec["right_projection"] = Rm["projection"]
    rec["left_region"] = Lm["region"]
    rec["right_region"] = Rm["region"]
    rec["left_hybrid"] = Lm["hybrid"]
    rec["right_hybrid"] = Rm["hybrid"]
    rec["left_artwork_id"] = Lm["artwork_id"]
    rec["right_artwork_id"] = Rm["artwork_id"]
    rec["includes_hybrid"] = "yes" if (Lm["hybrid"] == "yes" or Rm["hybrid"] == "yes") else "no"
    # required assertion for all runners
    assert rec["left_projection"] == works[left_id]["projection"], (
        f"left_projection != meta[{left_id}].projection"
    )
    assert rec["right_projection"] == works[right_id]["projection"], (
        f"right_projection != meta[{right_id}].projection"
    )
    return rec


def prefer_flags(works: dict[str, dict], preferred_id: str | None) -> dict:
    if not preferred_id:
        return {"prefer_linear": None, "prefer_west": None, "prefer_east": None}
    m = side_fields(works, preferred_id)
    return {
        "prefer_linear": m["projection"] == "linear",
        "prefer_west": is_west(m["tradition"]),
        "prefer_east": is_east(m["tradition"]),
    }
