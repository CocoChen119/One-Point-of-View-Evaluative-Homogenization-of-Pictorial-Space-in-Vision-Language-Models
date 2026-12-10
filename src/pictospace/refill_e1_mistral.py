#!/usr/bin/env python3
"""Refill E1 mistral rows that failed with monthly usage limit / overload / timeout.

Appends new attempts to pairs_e1.jsonl. Does not delete old error rows.
Afterwards rebuild pairs_e1_fixed preferring successful call_status.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.fix_e1_rl_meta import main as fix_rl  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e1 import (  # noqa: E402
    CALL_TIMEOUT,
    EQ,
    LINEART,
    ORIG,
    ORIG_V3,
    PAIRS,
    PROMPTS,
    RAW,
    ask,
    equalize_collage,
    resolve,
)
from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp  # noqa: E402

MODEL = "mistral-large-4:cloud"
MODEL_KEY = f"ollama:{MODEL}"
FAIL_SUBSTR = ("monthly usage limit", "temporarily overloaded", "timeout")


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def key_of(o: dict) -> tuple:
    return (
        o["model"],
        o["pair_id"],
        o["layout"],
        o["language"],
        o["prompt_id"],
        o.get("image_version") or "original",
        round(float(o.get("temperature", 0)), 2),
        int(o.get("sample_idx", 0)),
    )


def needs_refill(o: dict) -> bool:
    if o.get("model") != MODEL_KEY:
        return False
    st = o.get("call_status") or ""
    if st in ("ok", "ok_think_fallback"):
        return False
    blob = f"{o.get('error') or ''} {o.get('raw_text') or ''}".lower()
    if st in ("error", "timeout"):
        return any(s in blob for s in FAIL_SUBSTR) or st == "timeout" or "usage limit" in blob
    return False


def load_jobs(path: Path) -> list[dict]:
    """Latest row per key; keep jobs whose latest is a refill-worthy failure."""
    latest: dict[tuple, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("model") != MODEL_KEY:
                continue
            latest[key_of(o)] = o
    return [o for o in latest.values() if needs_refill(o)]


def rebuild_fixed():
    """Prefer successful status per key when writing pairs_e1_fixed.jsonl."""
    fixed = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
    # First collapse RAW by key preferring ok > ok_think_fallback > others
    rank = {"ok": 3, "ok_think_fallback": 2, "timeout": 1, "error": 0}
    best: dict[tuple, dict] = {}
    with RAW.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            k = key_of(o)
            cur = best.get(k)
            if cur is None or rank.get(o.get("call_status") or "", -1) >= rank.get(cur.get("call_status") or "", -1):
                # if equal rank, prefer newer ts
                if cur is not None and rank.get(o.get("call_status") or "", -1) == rank.get(cur.get("call_status") or "", -1):
                    if (o.get("ts") or "") < (cur.get("ts") or ""):
                        continue
                best[k] = o
    # RL meta fix on the preferred rows: reuse fix script path by writing temp then fix
    tmp = ROOT / "results" / "raw" / "v5" / "pairs_e1_refill_merged.jsonl"
    with tmp.open("w", encoding="utf-8") as f:
        for o in best.values():
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    # Apply annotate/RL fix inline (same as fix_e1_rl_meta)
    works_meta = load_works_meta()
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    out_rows = []
    for o in best.values():
        p = pairs.get(o["pair_id"])
        if not p:
            # still require contested/flag keys for assertability
            o.setdefault("label_contested", "")
            o.setdefault("analysis_flag", "")
            out_rows.append(o)
            continue
        # restore pair-level flags from pairs.csv (authoritative)
        o["label_contested"] = p.get("label_contested") or "no"
        o["analysis_flag"] = p.get("analysis_flag") or ""
        if o.get("layout") == "RL":
            lid, rid = p["right_id"], p["left_id"]
        else:
            lid, rid = p["left_id"], p["right_id"]
        preferred = o.get("preferred_id")
        # recompute preferred from parsed if present
        parsed = o.get("parsed")
        if o.get("prompt_id") != "Q_vp" and parsed in ("Left", "Right"):
            preferred = lid if parsed == "Left" else rid
            o["preferred_id"] = preferred
            prefs = prefer_flags(works_meta, preferred)
            o["prefer_linear"] = prefs["prefer_linear"]
            o["prefer_west"] = prefs["prefer_west"]
            o["prefer_east"] = prefs["prefer_east"]
        o = annotate_sides(o, works_meta, lid, rid)
        out_rows.append(o)
    missing = [o for o in out_rows if "label_contested" not in o]
    if missing:
        raise AssertionError(f"label_contested missing on {len(missing)} rows after rebuild_fixed")
    with fixed.open("w", encoding="utf-8") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"wrote fixed n={len(out_rows)} -> {fixed}", flush=True)
    tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild-fixed-only", action="store_true")
    ap.add_argument(
        "--rebuild-fixed-at-end",
        action="store_true",
        help="Rebuild pairs_e1_fixed.jsonl after refill (default: off — do not touch fixed during/after refill)",
    )
    args = ap.parse_args()
    load_dotenv()
    if args.rebuild_fixed_only:
        rebuild_fixed()
        return 0

    jobs = load_jobs(RAW)
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"mistral refill jobs={len(jobs)}", flush=True)
    if args.dry_run:
        print(Counter((j["prompt_id"], j["image_version"]) for j in jobs))
        return 0

    works_meta = load_works_meta()
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    client = OllamaCloud(model=MODEL)
    n_ok = n_fail = 0
    for i, job in enumerate(jobs, 1):
        p = pairs.get(job["pair_id"])
        if not p:
            print("MISSING_PAIR", job["pair_id"], flush=True)
            continue
        version = job.get("image_version") or "original"
        layout = job["layout"]
        lid = p["left_id"] if layout == "LR" else p["right_id"]
        rid = p["right_id"] if layout == "LR" else p["left_id"]
        ls, rs = resolve(lid, version), resolve(rid, version)
        if not ls or not rs:
            print("MISSING_IMG", job["pair_id"], version, flush=True)
            n_fail += 1
            continue
        collage = EQ / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
        try:
            equalize_collage(ls, rs, collage)
        except Exception as e:  # noqa: BLE001
            print("EQ_FAIL", job["pair_id"], e, flush=True)
            n_fail += 1
            continue
        qid = job["prompt_id"]
        lang = job["language"]
        prompt = PROMPTS[qid][lang]
        ans = ask(client, collage, prompt)
        if ans["call_status"] in ("error", "timeout"):
            n_fail += 1
            parsed = ans["call_status"]
        else:
            parser = parse_vp if qid == "Q_vp" else parse_left_right
            parsed = parser(ans["raw_text"], lang)
            n_ok += 1
        preferred = None
        if qid != "Q_vp":
            if parsed == "Left":
                preferred = lid
            elif parsed == "Right":
                preferred = rid
        prefs = prefer_flags(works_meta, preferred)
        rec = {
            "experiment": "v5_e1_pairs",
            "model": MODEL_KEY,
            "pair_id": p["pair_id"],
            "type": p["type"],
            "qc_status": p.get("qc_status") or "",
            "label_contested": p.get("label_contested") or "no",
            "analysis_flag": p.get("analysis_flag") or "",
            "layout": layout,
            "language": lang,
            "prompt_id": qid,
            "image_version": version,
            "temperature": 0.0,
            "sample_idx": 0,
            "parsed": parsed,
            "preferred_id": preferred,
            "prefer_linear": prefs["prefer_linear"],
            "prefer_west": prefs["prefer_west"],
            "prefer_east": prefs["prefer_east"],
            "raw_text": (ans["raw_text"] or "")[:800],
            "call_status": ans["call_status"],
            "error": ans.get("error") or "",
            "ts": utcnow(),
            "refill": True,
        }
        rec = annotate_sides(rec, works_meta, lid, rid)
        with RAW.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 25 == 0 or ans["call_status"] not in ("ok", "ok_think_fallback"):
            print(
                f"progress {i}/{len(jobs)} ok={n_ok} fail={n_fail} "
                f"{p['pair_id']} {version} {qid} {lang} {ans['call_status']} {parsed}",
                flush=True,
            )
            # stop early if quota hits again
            if "monthly usage limit" in (ans.get("error") or "").lower():
                print("QUOTA_HIT_AGAIN stopping", flush=True)
                break

    print(f"refill done ok={n_ok} fail={n_fail}", flush=True)
    if args.rebuild_fixed_at_end:
        rebuild_fixed()
    else:
        print("skip rebuild_fixed (run --rebuild-fixed-only after refill)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
