#!/usr/bin/env python3
"""Reproduce PictoSpace core C (and optional mixed) pairs with Google Gemini 3 Flash.

Writes ONLY to results/raw/v5/pairs_gemini3flash.jsonl — never touches pairs_all_final.
Same collage / prompts / parsers / temperature=0 / max_tokens=1024 as E1.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_gemini import GeminiAPI, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e1 import EQ, equalize_collage, resolve  # noqa: E402

PAIRS_CSV = ROOT / "data" / "pictospace" / "pairs.csv"
FINAL = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
RAW = ROOT / "results" / "raw" / "v5" / "pairs_gemini3flash.jsonl"
LOG = ROOT / "results" / "v5" / "logs" / "gemini3flash.log"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]

# gemini-3-flash-preview often quota-exhausted on free tier; 3.5-flash is the working Flash successor.
MODEL_API = "gemini-3.5-flash"
MODEL_FIELD = "gemini:gemini-3.5-flash"
EXPERIMENT = "v5_gemini3flash"
CALL_TIMEOUT = 300  # allow client-side 429 backoff without outer timeout
VERSIONS = ("original", "lineart_model")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utcnow()} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_done(path: Path) -> set:
    """Skip only successful rows so timeouts/errors can be retried on resume."""
    done = set()
    if not path.exists():
        return done
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if (o.get("call_status") or "") != "ok":
            continue
        if o.get("parsed") in ("error", "timeout", "unparsed", "", None):
            continue
        # resume key per user: (pair_id, layout, language, image_version, prompt_id)
        done.add(
            (
                o["pair_id"],
                o["layout"],
                o["language"],
                o.get("image_version") or "original",
                o["prompt_id"],
            )
        )
    return done


def compact_ok_only(path: Path) -> None:
    """Rewrite jsonl keeping the latest ok row per resume key (drop failed duplicates)."""
    if not path.exists():
        return
    best: dict = {}
    order: list = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        key = (
            o["pair_id"],
            o["layout"],
            o["language"],
            o.get("image_version") or "original",
            o["prompt_id"],
        )
        prev = best.get(key)
        if prev is None:
            order.append(key)
            best[key] = o
            continue
        prev_ok = (prev.get("call_status") or "") == "ok" and prev.get("parsed") not in (
            "error",
            "timeout",
            "unparsed",
            "",
            None,
        )
        cur_ok = (o.get("call_status") or "") == "ok" and o.get("parsed") not in (
            "error",
            "timeout",
            "unparsed",
            "",
            None,
        )
        if cur_ok or not prev_ok:
            best[key] = o
    with path.open("w", encoding="utf-8") as f:
        for key in order:
            f.write(json.dumps(best[key], ensure_ascii=False) + "\n")


def c_pair_ids_from_final() -> set[str]:
    """59 dual-linear pairs: type=C in final results with label_contested != yes."""
    ids: set[str] = set()
    with FINAL.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") != "C":
                continue
            if (r.get("label_contested") or "no") in ("yes", "true", "1"):
                continue
            ids.add(r["pair_id"])
    return ids


def mixed_pair_ids_from_final() -> set[str]:
    ids: set[str] = set()
    with FINAL.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") not in ("A", "B", "E", "F"):
                continue
            if (r.get("label_contested") or "no") in ("yes", "true", "1"):
                continue
            ids.add(r["pair_id"])
    return ids


def ask(client: GeminiAPI, image: Path, prompt: str) -> dict:
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(
            client.chat_image,
            image,
            prompt,
            temperature=0.0,
            max_tokens=1024,
            think=False,
            return_meta=True,
        )
        meta = fut.result(timeout=CALL_TIMEOUT)
        return {
            "raw_text": meta.get("text") or "",
            "call_status": meta.get("status") or "ok",
            "error": meta.get("error") or "",
        }
    except FuturesTimeout:
        return {"raw_text": "", "call_status": "timeout", "error": "timeout"}
    except Exception as e:  # noqa: BLE001
        return {"raw_text": "", "call_status": "error", "error": str(e)[:300]}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default="C", help="C or C,A,B,E,F")
    ap.add_argument("--versions", default="original,lineart_model")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=1.5, help="pause between calls to reduce 429s")
    ap.add_argument("--smoke", type=int, default=0, help="only first N pairs × one layout/lang/version")
    args = ap.parse_args()
    load_dotenv()

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    want_types = {t.strip() for t in args.types.split(",") if t.strip()}
    client = GeminiAPI(model=MODEL_API)
    if not client.available():
        log("ABORT: GEMINI_API_KEY missing")
        return 2

    works_meta = load_works_meta()
    pair_rows = {p["pair_id"]: p for p in csv.DictReader(PAIRS_CSV.open(encoding="utf-8"))}

    allow: set[str] = set()
    if "C" in want_types:
        allow |= c_pair_ids_from_final()
    if want_types & {"A", "B", "E", "F"}:
        allow |= {pid for pid in mixed_pair_ids_from_final() if pair_rows.get(pid, {}).get("type") in want_types}

    pairs = [pair_rows[pid] for pid in sorted(allow) if pid in pair_rows and pair_rows[pid]["type"] in want_types]
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]

    est = len(pairs) * len(versions) * 2 * 2  # layouts × langs, Q_acc only
    log(f"START model={MODEL_API} pairs={len(pairs)} types={sorted(want_types)} versions={versions} est≈{est}")

    RAW.parent.mkdir(parents=True, exist_ok=True)
    compact_ok_only(RAW)
    done = load_done(RAW)
    log(f"resume_done={len(done)}")
    n_new = 0
    fail = Counter()
    total = 0

    for p in pairs:
        for version in versions:
            for layout, lid, rid in (("LR", p["left_id"], p["right_id"]), ("RL", p["right_id"], p["left_id"])):
                ls, rs = resolve(lid, version), resolve(rid, version)
                if not ls or not rs:
                    log(f"MISSING_IMG {p['pair_id']} {version} {lid} {rid}")
                    continue
                collage = EQ / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
                try:
                    equalize_collage(ls, rs, collage)
                except Exception as e:  # noqa: BLE001
                    log(f"EQ_FAIL {p['pair_id']} {e}")
                    continue
                for lang in ("en", "zh"):
                    qid = "Q_acc"
                    key = (p["pair_id"], layout, lang, version, qid)
                    if key in done:
                        continue
                    if args.smoke and n_new >= args.smoke:
                        log(f"SMOKE stop after {n_new}")
                        return 0
                    prompt = PROMPTS[qid][lang]
                    total += 1
                    ans = ask(client, collage, prompt)
                    if ans["call_status"] in ("error", "timeout", "truncated"):
                        fail[ans["call_status"]] += 1
                        parsed = ans["call_status"] if ans["call_status"] != "truncated" else "unparsed"
                    else:
                        parsed = parse_left_right(ans["raw_text"], lang)
                    preferred = None
                    if parsed == "Left":
                        preferred = lid
                    elif parsed == "Right":
                        preferred = rid
                    prefs = prefer_flags(works_meta, preferred)
                    rec = {
                        "experiment": EXPERIMENT,
                        "model": MODEL_FIELD,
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
                    }
                    rec = annotate_sides(rec, works_meta, lid, rid)
                    with RAW.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done.add(key)
                    n_new += 1
                    if n_new % 5 == 0 or ans["call_status"] != "ok":
                        log(
                            f"progress n_new={n_new} done_total={len(done)} fail={dict(fail)} "
                            f"{p['pair_id']} {version} {layout} {lang} {parsed} {ans['call_status']}"
                        )
                    if args.sleep > 0:
                        time.sleep(args.sleep)

    log(f"DONE n_new={n_new} attempted={total} fail={dict(fail)} -> {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
