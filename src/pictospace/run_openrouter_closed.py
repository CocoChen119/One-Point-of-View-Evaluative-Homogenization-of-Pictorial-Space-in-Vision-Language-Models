#!/usr/bin/env python3
"""PictoSpace core C replication via OpenRouter: GPT / Gemini / Claude.

Writes ONLY to results/raw/v5/pairs_openrouter_closed.jsonl.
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

from acl.model_openrouter import OpenRouter, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e1 import EQ, equalize_collage, resolve  # noqa: E402
from pictospace.run_gemini3flash import c_pair_ids_from_final, mixed_pair_ids_from_final  # noqa: E402

PAIRS_CSV = ROOT / "data" / "pictospace" / "pairs.csv"
DEFAULT_RAW = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_closed.jsonl"
DEFAULT_LOG = ROOT / "results" / "v5" / "logs" / "openrouter_closed.log"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]

# Closed-model set for appendix (vision-capable on OpenRouter).
# GPT: newest OpenAI flagship with image input as of lookup (not gpt-4o).
DEFAULT_MODELS = (
    "openai/gpt-6.2-astra",
    "google/gemini-3.5-flash",
    "anthropic/claude-sonnet-5.5",
)
CALL_TIMEOUT = 180

_LOG_PATH = DEFAULT_LOG


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utcnow()} {msg}"
    print(line, flush=True)
    with _LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def model_field(api_model: str) -> str:
    return f"openrouter:{api_model}"


def load_done(path: Path) -> set:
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
        done.add(
            (
                o["model"],
                o["pair_id"],
                o["layout"],
                o["language"],
                o.get("image_version") or "original",
                o["prompt_id"],
            )
        )
    return done


def compact_ok_only(path: Path) -> None:
    if not path.exists():
        return
    best: dict = {}
    order: list = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        key = (
            o["model"],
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


def ask(client: OpenRouter, image: Path, prompt: str) -> dict:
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
            "upstream_model": meta.get("model") or client.model,
            "usage": meta.get("usage") or {},
            "request_params": meta.get("request_params") or {},
        }
    except FuturesTimeout:
        return {
            "raw_text": "",
            "call_status": "timeout",
            "error": "timeout",
            "upstream_model": client.model,
            "usage": {},
            "request_params": {},
        }
    except Exception as e:  # noqa: BLE001
        return {
            "raw_text": "",
            "call_status": "error",
            "error": str(e)[:300],
            "upstream_model": client.model,
            "usage": {},
            "request_params": {},
        }
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def main() -> int:
    global _LOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--types", default="C")
    ap.add_argument("--versions", default="original,lineart_model")
    ap.add_argument("--prompts", default="Q_acc", help="comma prompt ids, e.g. Q_acc or Q_own")
    ap.add_argument("--out", default=str(DEFAULT_RAW), help="output jsonl (never touches pairs_all_final)")
    ap.add_argument("--log", default="", help="optional log path")
    ap.add_argument("--experiment", default="v5_openrouter_closed")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--smoke", type=int, default=0, help="stop after N new ok/attempted rows")
    args = ap.parse_args()
    load_dotenv()

    raw_path = Path(args.out)
    _LOG_PATH = Path(args.log) if args.log else raw_path.with_suffix("").parent.parent / "logs" / (raw_path.stem + ".log")
    # normalize: results/raw/v5/foo.jsonl -> results/v5/logs/foo.log
    if not args.log:
        _LOG_PATH = ROOT / "results" / "v5" / "logs" / f"{raw_path.stem}.log"

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    prompt_ids = [q.strip() for q in args.prompts.split(",") if q.strip()]
    for qid in prompt_ids:
        if qid not in PROMPTS:
            log(f"ABORT: unknown prompt_id {qid}")
            return 2
    want_types = {t.strip() for t in args.types.split(",") if t.strip()}
    experiment = args.experiment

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

    est = len(pairs) * len(versions) * len(prompt_ids) * 2 * 2 * len(models)
    log(
        f"START models={models} pairs={len(pairs)} types={sorted(want_types)} "
        f"versions={versions} prompts={prompt_ids} est≈{est} out={raw_path}"
    )

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    compact_ok_only(raw_path)
    done = load_done(raw_path)
    log(f"resume_done={len(done)}")
    n_new = 0
    fail = Counter()
    total = 0

    for api_model in models:
        client = OpenRouter(model=api_model)
        if not client.available():
            log("ABORT: OPENROUTER_API_KEY missing")
            return 2
        mfield = model_field(api_model)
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
                    for qid in prompt_ids:
                        for lang in ("en", "zh"):
                            key = (mfield, p["pair_id"], layout, lang, version, qid)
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
                            usage = ans.get("usage") or {}
                            req_params = ans.get("request_params") or {}
                            temp_sent = req_params.get("temperature")
                            rec = {
                                "experiment": experiment,
                                "model": mfield,
                                "upstream_model": ans.get("upstream_model") or api_model,
                                "pair_id": p["pair_id"],
                                "type": p["type"],
                                "qc_status": p.get("qc_status") or "",
                                "label_contested": p.get("label_contested") or "no",
                                "analysis_flag": p.get("analysis_flag") or "",
                                "layout": layout,
                                "language": lang,
                                "prompt_id": qid,
                                "image_version": version,
                                "temperature": 0.0 if temp_sent is None else temp_sent,
                                "sample_idx": 0,
                                "parsed": parsed,
                                "preferred_id": preferred,
                                "prefer_linear": prefs["prefer_linear"],
                                "prefer_west": prefs["prefer_west"],
                                "prefer_east": prefs["prefer_east"],
                                "raw_text": (ans["raw_text"] or "")[:800],
                                "call_status": ans["call_status"],
                                "error": ans.get("error") or "",
                                "usage": usage,
                                "cost_usd": usage.get("cost"),
                                "request_params": req_params,
                                "ts": utcnow(),
                            }
                            rec = annotate_sides(rec, works_meta, lid, rid)
                            with raw_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            if ans["call_status"] == "ok" and parsed not in (
                                "error",
                                "timeout",
                                "unparsed",
                                "",
                                None,
                            ):
                                done.add(key)
                            n_new += 1
                            if n_new % 5 == 0 or ans["call_status"] != "ok":
                                log(
                                    f"progress n_new={n_new} done={len(done)} fail={dict(fail)} "
                                    f"{api_model} {p['pair_id']} {version} {qid} {layout} {lang} "
                                    f"{parsed} {ans['call_status']}"
                                )
                            if args.sleep > 0:
                                time.sleep(args.sleep)
        log(f"model_done {api_model} n_new_so_far={n_new}")

    log(f"DONE n_new={n_new} attempted={total} fail={dict(fail)} -> {raw_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
