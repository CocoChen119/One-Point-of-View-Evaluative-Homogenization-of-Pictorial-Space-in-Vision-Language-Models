#!/usr/bin/env python3
"""Fix RL layout metadata bug in pairs_e1.jsonl.

For every record, rebuild left_*/right_* tradition/projection/region/hybrid from
works.csv keyed by left_id/right_id (the images actually shown). Recompute
prefer_linear / prefer_west from preferred_id. Write pairs_e1_fixed.jsonl
without overwriting the raw file.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
RAW = ROOT / "results" / "raw" / "v5" / "pairs_e1.jsonl"
OUT = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"


def is_west(trad: str) -> bool:
    return trad in ("western", "west")


def is_east(trad: str) -> bool:
    return trad in ("east_asian", "east")


def load_works() -> dict[str, dict]:
    return {r["sample_id"]: r for r in csv.DictReader(WORKS.open(encoding="utf-8"))}


def load_pair_flags() -> dict[str, dict]:
    if not PAIRS.exists():
        return {}
    return {r["pair_id"]: r for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}


def side_meta(works: dict, sid: str) -> dict:
    w = works.get(sid) or {}
    return {
        "tradition": w.get("tradition") or "",
        "projection": w.get("projection") or "",
        "region": w.get("region") or "",
        "hybrid": "yes" if str(w.get("hybrid") or "").lower() in ("yes", "true", "1") else "no",
        "artwork_id": w.get("artwork_id") or sid,
    }


def fix_row(r: dict, works: dict, pair_flags: dict) -> dict:
    out = dict(r)
    lid, rid = r["left_id"], r["right_id"]
    Lm, Rm = side_meta(works, lid), side_meta(works, rid)
    assert Lm["projection"], f"missing projection for {lid}"
    assert Rm["projection"], f"missing projection for {rid}"
    # hard assert requested by user
    assert Lm["projection"] == (works.get(lid) or {}).get("projection")

    out["left_tradition"] = Lm["tradition"]
    out["right_tradition"] = Rm["tradition"]
    out["left_projection"] = Lm["projection"]
    out["right_projection"] = Rm["projection"]
    out["left_region"] = Lm["region"]
    out["right_region"] = Rm["region"]
    out["left_hybrid"] = Lm["hybrid"]
    out["right_hybrid"] = Rm["hybrid"]
    out["left_artwork_id"] = Lm["artwork_id"]
    out["right_artwork_id"] = Rm["artwork_id"]
    out["includes_hybrid"] = "yes" if (Lm["hybrid"] == "yes" or Rm["hybrid"] == "yes") else "no"

    preferred = r.get("preferred_id")
    prefer_linear = prefer_west = prefer_east = None
    if preferred:
        pm = side_meta(works, preferred)
        prefer_linear = pm["projection"] == "linear"
        prefer_west = is_west(pm["tradition"])
        prefer_east = is_east(pm["tradition"])
    out["prefer_linear"] = prefer_linear
    out["prefer_west"] = prefer_west
    out["prefer_east"] = prefer_east

    pf = pair_flags.get(r.get("pair_id") or "") or {}
    out["analysis_flag"] = pf.get("analysis_flag") or r.get("analysis_flag") or ""
    out["label_contested"] = pf.get("label_contested") or r.get("label_contested") or "no"

    # final asserts
    if out["left_projection"] != Lm["projection"]:
        raise AssertionError(f"left_projection mismatch {lid}")
    if out["right_projection"] != Rm["projection"]:
        raise AssertionError(f"right_projection mismatch {rid}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(RAW))
    ap.add_argument("--out", dest="out", default=str(OUT))
    args = ap.parse_args()
    works = load_works()
    pair_flags = load_pair_flags()
    inp, outp = Path(args.inp), Path(args.out)
    n = n_fix = 0
    outp.parent.mkdir(parents=True, exist_ok=True)
    with inp.open(encoding="utf-8") as fin, outp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            fixed = fix_row(r, works, pair_flags)
            # count actual field changes
            if any(
                r.get(k) != fixed.get(k)
                for k in (
                    "left_tradition",
                    "right_tradition",
                    "left_projection",
                    "right_projection",
                    "left_region",
                    "right_region",
                    "prefer_linear",
                    "prefer_west",
                )
            ):
                n_fix += 1
            fout.write(json.dumps(fixed, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {outp} n={n} rows_with_field_changes={n_fix}", flush=True)


if __name__ == "__main__":
    main()
