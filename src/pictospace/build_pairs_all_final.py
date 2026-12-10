#!/usr/bin/env python3
"""Build results/raw/v5/pairs_all_final.jsonl.

Merges preferred rows from pairs_e1.jsonl (includes v5_e1_pairs + new_c + diversity),
applies RL layout meta fix, and attaches label_contested / analysis_flag / design_id.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402

RAW = ROOT / "results" / "raw" / "v5" / "pairs_e1.jsonl"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
OUT = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"


def key_of(o: dict) -> tuple:
    return (
        o.get("model"),
        o.get("pair_id"),
        o.get("layout"),
        o.get("language"),
        o.get("prompt_id"),
        o.get("image_version") or "original",
        round(float(o.get("temperature", 0) or 0), 2),
        int(o.get("sample_idx", 0) or 0),
    )


def design_of(works: dict[str, dict], sid: str) -> str:
    w = works.get(sid) or {}
    return (w.get("design_id") or w.get("artwork_id") or sid or "").strip()


def collapse_best(path: Path) -> dict[tuple, dict]:
    rank = {"ok": 3, "ok_think_fallback": 2, "timeout": 1, "error": 0}
    best: dict[tuple, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            k = key_of(o)
            cur = best.get(k)
            if cur is None:
                best[k] = o
                continue
            r_new = rank.get(o.get("call_status") or "", -1)
            r_old = rank.get(cur.get("call_status") or "", -1)
            if r_new > r_old or (r_new == r_old and (o.get("ts") or "") >= (cur.get("ts") or "")):
                best[k] = o
    return best


def main():
    works_meta = load_works_meta()
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    # Prefer raw collapse (includes latest diversity/new_c); fall back to fixed file if raw missing
    if RAW.exists():
        best = collapse_best(RAW)
        print(f"collapsed raw keys={len(best)}", flush=True)
    elif FIXED.exists():
        best = {key_of(json.loads(l)): json.loads(l) for l in FIXED.open() if l.strip()}
        print(f"from fixed keys={len(best)}", flush=True)
    else:
        raise SystemExit("no pairs_e1.jsonl or pairs_e1_fixed.jsonl")

    out_rows = []
    for o in best.values():
        p = pairs.get(o.get("pair_id") or "")
        if p:
            o["label_contested"] = p.get("label_contested") or "no"
            o["analysis_flag"] = p.get("analysis_flag") or ""
            o["qc_status"] = p.get("qc_status") or o.get("qc_status") or ""
            o["type"] = p.get("type") or o.get("type") or ""
            if o.get("layout") == "RL":
                lid, rid = p["right_id"], p["left_id"]
            else:
                lid, rid = p["left_id"], p["right_id"]
            parsed = o.get("parsed")
            if o.get("prompt_id") != "Q_vp" and parsed in ("Left", "Right"):
                preferred = lid if parsed == "Left" else rid
                o["preferred_id"] = preferred
                prefs = prefer_flags(works_meta, preferred)
                o["prefer_linear"] = prefs["prefer_linear"]
                o["prefer_west"] = prefs["prefer_west"]
                o["prefer_east"] = prefs["prefer_east"]
            o = annotate_sides(o, works_meta, lid, rid)
            o["left_design_id"] = design_of(works_meta, lid)
            o["right_design_id"] = design_of(works_meta, rid)
            # pair-level design: east design if C/D else left
            o["design_id"] = o["left_design_id"]
            if o.get("type") in ("C", "D", "E", "H"):
                if (o.get("left_tradition") or "") in ("east_asian", "east"):
                    o["design_id"] = o["left_design_id"]
                elif (o.get("right_tradition") or "") in ("east_asian", "east"):
                    o["design_id"] = o["right_design_id"]
        else:
            o.setdefault("label_contested", "")
            o.setdefault("analysis_flag", "")
            lid = o.get("left_id") or ""
            rid = o.get("right_id") or ""
            o["left_design_id"] = design_of(works_meta, lid) if lid else ""
            o["right_design_id"] = design_of(works_meta, rid) if rid else ""
            o["design_id"] = o["left_design_id"] or o["right_design_id"]
        out_rows.append(o)

    missing = [o for o in out_rows if "label_contested" not in o or "design_id" not in o]
    if missing:
        raise AssertionError(f"missing fields on {len(missing)} rows")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    # also refresh pairs_e1_fixed as alias of same content (minus requiring design for older scripts)
    with FIXED.open("w", encoding="utf-8") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    from collections import Counter

    exp = Counter(o.get("experiment") or "" for o in out_rows)
    print(f"wrote {OUT} n={len(out_rows)} experiments={dict(exp)}", flush=True)
    print(f"refreshed {FIXED}", flush=True)


if __name__ == "__main__":
    main()
