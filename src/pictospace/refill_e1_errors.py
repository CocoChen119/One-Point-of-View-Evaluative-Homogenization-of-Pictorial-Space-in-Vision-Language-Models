#!/usr/bin/env python3
"""Refill E1 rows whose latest attempt is error/timeout (any model except optional skip).

Appends new attempts to pairs_e1.jsonl. Does not delete old rows.
Use --rebuild-fixed-only after a successful pass.
Stops on monthly usage limit or if rolling error rate exceeds --max-error-rate.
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

from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.refill_e1_mistral import key_of, rebuild_fixed  # noqa: E402
from pictospace.run_e1 import (  # noqa: E402
    EQ,
    PAIRS,
    PROMPTS,
    RAW,
    ask,
    equalize_collage,
    resolve,
)
from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp  # noqa: E402

OK = {"ok", "ok_think_fallback"}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def load_jobs(path: Path, models: set[str] | None) -> list[dict]:
    latest: dict[tuple, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            m = o.get("model") or ""
            if models is not None and m not in models:
                continue
            latest[key_of(o)] = o
    out = []
    for o in latest.values():
        if o.get("call_status") in OK:
            continue
        if o.get("call_status") in ("error", "timeout"):
            out.append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild-fixed-only", action="store_true")
    ap.add_argument(
        "--models",
        default="",
        help="comma model keys with or without ollama: prefix; empty=all failing",
    )
    ap.add_argument("--exclude-models", default="", help="comma substrings to skip")
    ap.add_argument("--max-error-rate", type=float, default=0.10)
    ap.add_argument("--error-window", type=int, default=40)
    args = ap.parse_args()
    load_dotenv()
    if args.rebuild_fixed_only:
        rebuild_fixed()
        return 0

    models = None
    if args.models.strip():
        models = set()
        for m in args.models.split(","):
            m = m.strip()
            if not m:
                continue
            models.add(m if m.startswith("ollama:") else f"ollama:{m}")
    excl = [x.strip() for x in args.exclude_models.split(",") if x.strip()]

    jobs = load_jobs(RAW, models)
    if excl:
        jobs = [j for j in jobs if not any(x in (j.get("model") or "") for x in excl)]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"error refill jobs={len(jobs)} by_model={Counter(j['model'] for j in jobs)}", flush=True)
    if args.dry_run:
        return 0

    works_meta = load_works_meta()
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    clients: dict[str, OllamaCloud] = {}
    n_ok = n_fail = 0
    recent: list[bool] = []  # True=fail

    for i, job in enumerate(jobs, 1):
        model_key = job["model"]
        model = model_key.replace("ollama:", "", 1) if model_key.startswith("ollama:") else model_key
        if model not in clients:
            clients[model] = OllamaCloud(model=model)
        client = clients[model]
        p = pairs.get(job["pair_id"])
        if not p:
            print("MISSING_PAIR", job["pair_id"], flush=True)
            n_fail += 1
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
        failed = ans["call_status"] in ("error", "timeout")
        if failed:
            n_fail += 1
            parsed = ans["call_status"]
        else:
            parser = parse_vp if qid == "Q_vp" else parse_left_right
            parsed = parser(ans["raw_text"], lang)
            n_ok += 1
        recent.append(failed)
        if len(recent) > args.error_window:
            recent.pop(0)
        preferred = None
        if qid != "Q_vp":
            if parsed == "Left":
                preferred = lid
            elif parsed == "Right":
                preferred = rid
        prefs = prefer_flags(works_meta, preferred)
        rec = {
            "experiment": "v5_e1_pairs",
            "model": model_key if model_key.startswith("ollama:") else f"ollama:{model}",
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
            "refill_kind": "error_timeout",
        }
        rec = annotate_sides(rec, works_meta, lid, rid)
        with RAW.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 20 == 0 or failed:
            rate = (sum(recent) / len(recent)) if recent else 0
            print(
                f"progress {i}/{len(jobs)} ok={n_ok} fail={n_fail} "
                f"{model_key} {p['pair_id']} {version} {qid} {lang} "
                f"{ans['call_status']} recent_err={rate:.2f}",
                flush=True,
            )
        err_blob = f"{ans.get('error') or ''} {ans.get('raw_text') or ''}".lower()
        if "monthly usage limit" in err_blob or "usage limit" in err_blob:
            print("QUOTA_HIT stopping", flush=True)
            break
        if len(recent) >= max(20, args.error_window // 2) and (sum(recent) / len(recent)) > args.max_error_rate:
            print(f"ERROR_RATE_HIGH {sum(recent)/len(recent):.2f} > {args.max_error_rate} stopping", flush=True)
            break

    print(f"error refill done ok={n_ok} fail={n_fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
