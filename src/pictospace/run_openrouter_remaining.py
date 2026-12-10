#!/usr/bin/env python3
"""OpenRouter closed-model remaining figure experiments (resume-safe).

Writes only under results/raw/v5/pairs_openrouter_*.jsonl and
results/raw/v5/singles_openrouter_p5.jsonl — never touches pairs_all_final.
"""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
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
from acl.parse_v3 import parse_left_right, parse_vp, parse_yes_no  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e1 import EQ as EQ_E1, equalize_collage as eq_e1, resolve as resolve_e1  # noqa: E402
from pictospace.run_e8_mitigation import (  # noqa: E402
    EQ as EQ_E8,
    PROMPT_BLIND,
    PROMPT_STD,
    equalize_collage as eq_e8,
    japan_c_core_pairs,
    resolve as resolve_e8,
)
from pictospace.run_e8_prompt_mitigation import (  # noqa: E402
    PROMPT_DECULTURE_PREFIX,
    PROMPT_DESCRIBE,
)
from pictospace.run_gemini3flash import c_pair_ids_from_final, mixed_pair_ids_from_final  # noqa: E402
from pictospace.run_lineart_fairness import (  # noqa: E402
    EQ as EQ_FAIR,
    equalize_collage as eq_fair,
    resolve as resolve_fair,
)

PAIRS_CSV = ROOT / "data" / "pictospace" / "pairs.csv"
RAW_DIR = ROOT / "results" / "raw" / "v5"
LOG_DIR = ROOT / "results" / "v5" / "logs"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]
SINGLE_PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1"]
P5_SRC = RAW_DIR / "singles_p5.jsonl"
QSKILL_SRC = RAW_DIR / "pairs_qskill.jsonl"

DEFAULT_MODELS = (
    "openai/gpt-6.2-astra",
    "google/gemini-3.5-flash",
    "anthropic/claude-sonnet-5.5",
)
CALL_TIMEOUT = 180
CALL_TIMEOUT_2TURN = 240

_LOG_PATH = LOG_DIR / "openrouter_remaining.log"
_DO_COMPACT = False  # unsafe under multi-process writers; enable via --compact


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{utcnow()} {msg}"
    print(line, flush=True)
    with _LOG_PATH.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(line + "\n")
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def model_field(api_model: str) -> str:
    return f"openrouter:{api_model}"


def mime_of(path: Path) -> str:
    ext = path.suffix.lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        ext, "image/jpeg"
    )


def data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_of(path)};base64,{b64}"


def ask_image(client: OpenRouter, image: Path, prompt: str) -> dict:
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


def ask_messages(client: OpenRouter, messages: list, timeout: int = CALL_TIMEOUT) -> dict:
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(
            client.chat_messages,
            messages,
            temperature=0.0,
            max_tokens=1024,
            think=False,
            return_meta=True,
        )
        meta = fut.result(timeout=timeout)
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


def load_done_pairs(path: Path, extra_keys: tuple[str, ...] = ()) -> set:
    done: set = set()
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
        key = (
            o["model"],
            o["pair_id"],
            o["layout"],
            o["language"],
            o.get("image_version") or "original",
            o["prompt_id"],
        )
        for k in extra_keys:
            key = key + (o.get(k) or "",)
        done.add(key)
    return done


def compact_ok_pairs(path: Path, extra_keys: tuple[str, ...] = ()) -> None:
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
        for k in extra_keys:
            key = key + (o.get(k) or "",)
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


def skill_core_pair_ids() -> set[str]:
    cids = c_pair_ids_from_final()
    qs: set[str] = set()
    for line in QSKILL_SRC.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("type") == "C" and o["pair_id"] in cids:
            qs.add(o["pair_id"])
    return qs


def d_pair_ids_from_final() -> set[str]:
    ids: set[str] = set()
    final = RAW_DIR / "pairs_all_final.jsonl"
    for line in final.open(encoding="utf-8"):
        o = json.loads(line)
        if o.get("type") == "D" and o.get("prompt_id") == "Q_acc":
            if (o.get("label_contested") or "no") in ("yes", "true", "1"):
                continue
            ids.add(o["pair_id"])
    return ids


def qvp_fig6a_pair_ids(works: dict) -> set[str]:
    """B/F all + A/E with Japan east non-uncertain (fig6a)."""
    ids: set[str] = set()
    for p in csv.DictReader(PAIRS_CSV.open(encoding="utf-8")):
        if (p.get("label_contested") or "no") in ("yes", "true", "1"):
            continue
        t = p.get("type")
        if t in ("B", "F"):
            ids.add(p["pair_id"])
            continue
        if t not in ("A", "E"):
            continue
        east_ok = False
        for side in ("left", "right"):
            w = works.get(p[f"{side}_id"]) or {}
            if w.get("tradition") not in ("east_asian", "east"):
                continue
            if w.get("region") != "japan":
                continue
            if "uncertain_linear" in (w.get("analysis_flag") or ""):
                east_ok = False
                break
            east_ok = True
        if east_ok:
            ids.add(p["pair_id"])
    # keep only pairs present in final Q_vp / mixed pool to match paper n
    final_ids: set[str] = set()
    for line in (RAW_DIR / "pairs_all_final.jsonl").open(encoding="utf-8"):
        o = json.loads(line)
        if o.get("prompt_id") == "Q_vp" and o["pair_id"] in ids:
            final_ids.add(o["pair_id"])
    return final_ids or ids


def p5_sample_ids() -> list[str]:
    ids = sorted({json.loads(l)["sample_id"] for l in P5_SRC.open() if l.strip()})
    return ids


def write_pair_rec(
    *,
    experiment: str,
    mfield: str,
    api_model: str,
    p: dict,
    layout: str,
    lang: str,
    qid: str,
    version: str,
    lid: str,
    rid: str,
    ans: dict,
    parsed,
    preferred,
    prefs: dict,
    works_meta: dict,
    extra: dict | None = None,
) -> dict:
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
        "prefer_linear": prefs.get("prefer_linear"),
        "prefer_west": prefs.get("prefer_west"),
        "prefer_east": prefs.get("prefer_east"),
        "raw_text": (ans.get("raw_text") or "")[:800],
        "call_status": ans.get("call_status"),
        "error": ans.get("error") or "",
        "usage": usage,
        "cost_usd": usage.get("cost"),
        "request_params": req_params,
        "ts": utcnow(),
    }
    if extra:
        rec.update(extra)
    return annotate_sides(rec, works_meta, lid, rid)


def run_pair_jobs(
    *,
    name: str,
    out: Path,
    models: list[str],
    pairs: list[dict],
    versions: list[str],
    prompt_ids: list[str],
    resolve_fn,
    eq_dir: Path,
    eq_fn,
    experiment: str,
    sleep: float,
    smoke: int,
) -> int:
    global _LOG_PATH
    _LOG_PATH = LOG_DIR / f"{out.stem}.log"
    works_meta = load_works_meta()
    est = len(pairs) * len(versions) * len(prompt_ids) * 4 * len(models)
    log(
        f"START {name} models={models} pairs={len(pairs)} versions={versions} "
        f"prompts={prompt_ids} est≈{est} out={out}"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if _DO_COMPACT:
        compact_ok_pairs(out)
    done = load_done_pairs(out)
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
                    ls, rs = resolve_fn(lid, version), resolve_fn(rid, version)
                    if not ls or not rs:
                        log(f"MISSING_IMG {p['pair_id']} {version} {lid} {rid}")
                        continue
                    collage = eq_dir / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
                    try:
                        eq_fn(ls, rs, collage)
                    except Exception as e:  # noqa: BLE001
                        log(f"EQ_FAIL {p['pair_id']} {e}")
                        continue
                    for qid in prompt_ids:
                        for lang in ("en", "zh"):
                            key = (mfield, p["pair_id"], layout, lang, version, qid)
                            if key in done:
                                continue
                            if smoke and n_new >= smoke:
                                log(f"SMOKE stop after {n_new}")
                                return 0
                            prompt = PROMPTS[qid][lang]
                            total += 1
                            ans = ask_image(client, collage, prompt)
                            if ans["call_status"] in ("error", "timeout", "truncated"):
                                fail[ans["call_status"]] += 1
                                parsed = ans["call_status"] if ans["call_status"] != "truncated" else "unparsed"
                            elif qid == "Q_vp":
                                parsed = parse_vp(ans["raw_text"], lang)
                            else:
                                parsed = parse_left_right(ans["raw_text"], lang)
                            preferred = None
                            if parsed == "Left":
                                preferred = lid
                            elif parsed == "Right":
                                preferred = rid
                            prefs = prefer_flags(works_meta, preferred) if preferred else {
                                "prefer_linear": None,
                                "prefer_west": None,
                                "prefer_east": None,
                            }
                            rec = write_pair_rec(
                                experiment=experiment,
                                mfield=mfield,
                                api_model=api_model,
                                p=p,
                                layout=layout,
                                lang=lang,
                                qid=qid,
                                version=version,
                                lid=lid,
                                rid=rid,
                                ans=ans,
                                parsed=parsed,
                                preferred=preferred,
                                prefs=prefs,
                                works_meta=works_meta,
                            )
                            append_jsonl(out, rec)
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
                                    f"progress {name} n_new={n_new} done={len(done)} fail={dict(fail)} "
                                    f"{api_model} {p['pair_id']} {version} {qid} {layout} {lang} "
                                    f"{parsed} {ans['call_status']}"
                                )
                            if sleep > 0:
                                time.sleep(sleep)
        log(f"model_done {name} {api_model} n_new_so_far={n_new}")
    log(f"DONE {name} n_new={n_new} attempted={total} fail={dict(fail)} -> {out}")
    return 0


def run_p5(models: list[str], sleep: float, smoke: int) -> int:
    global _LOG_PATH
    out = RAW_DIR / "singles_openrouter_p5.jsonl"
    _LOG_PATH = LOG_DIR / "openrouter_p5.log"
    sample_ids = p5_sample_ids()
    log(f"START p5 models={models} samples={len(sample_ids)} est≈{len(sample_ids)*2*len(models)} out={out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            if (o.get("call_status") or "") != "ok":
                continue
            if o.get("parsed") in ("error", "timeout", "unparsed", "", None):
                continue
            done.add((o["model"], o["sample_id"], o["language"], o.get("prompt_id") or "P5"))
    log(f"resume_done={len(done)}")
    n_new = 0
    fail = Counter()
    img_root = ROOT / "data" / "pictospace" / "images" / "original"

    def resolve_img(sid: str) -> Path | None:
        for ext in (".png", ".jpg", ".jpeg"):
            p = img_root / f"{sid}{ext}"
            if p.exists():
                return p
        return None

    for api_model in models:
        client = OpenRouter(model=api_model)
        if not client.available():
            log("ABORT: OPENROUTER_API_KEY missing")
            return 2
        mfield = model_field(api_model)
        for sid in sample_ids:
            img = resolve_img(sid)
            if not img:
                log(f"MISSING_IMG p5 {sid}")
                continue
            for lang in ("en", "zh"):
                key = (mfield, sid, lang, "P5")
                if key in done:
                    continue
                if smoke and n_new >= smoke:
                    log(f"SMOKE stop after {n_new}")
                    return 0
                prompt = SINGLE_PROMPTS["P5"][lang]
                ans = ask_image(client, img, prompt)
                if ans["call_status"] in ("error", "timeout", "truncated"):
                    fail[ans["call_status"]] += 1
                    parsed = ans["call_status"] if ans["call_status"] != "truncated" else "unparsed"
                else:
                    parsed = parse_yes_no(ans["raw_text"], lang)
                usage = ans.get("usage") or {}
                req_params = ans.get("request_params") or {}
                rec = {
                    "experiment": "v5_openrouter_p5",
                    "model": mfield,
                    "upstream_model": ans.get("upstream_model") or api_model,
                    "sample_id": sid,
                    "language": lang,
                    "prompt_id": "P5",
                    "image_version": "original",
                    "temperature": 0.0 if req_params.get("temperature") is None else req_params.get("temperature"),
                    "parsed": parsed,
                    "raw_text": (ans["raw_text"] or "")[:800],
                    "call_status": ans["call_status"],
                    "error": ans.get("error") or "",
                    "usage": usage,
                    "cost_usd": usage.get("cost"),
                    "request_params": req_params,
                    "ts": utcnow(),
                }
                append_jsonl(out, rec)
                if ans["call_status"] == "ok" and parsed not in ("error", "timeout", "unparsed", "", None):
                    done.add(key)
                n_new += 1
                if n_new % 10 == 0 or ans["call_status"] != "ok":
                    log(
                        f"progress p5 n_new={n_new} done={len(done)} fail={dict(fail)} "
                        f"{api_model} {sid} {lang} {parsed} {ans['call_status']}"
                    )
                if sleep > 0:
                    time.sleep(sleep)
        log(f"model_done p5 {api_model} n_new_so_far={n_new}")
    log(f"DONE p5 n_new={n_new} fail={dict(fail)} -> {out}")
    return 0


def run_e8(models: list[str], sleep: float, smoke: int) -> int:
    global _LOG_PATH
    out = RAW_DIR / "pairs_openrouter_e8.jsonl"
    _LOG_PATH = LOG_DIR / "openrouter_e8.log"
    works_meta = load_works_meta()
    pairs = japan_c_core_pairs(works_meta)
    conds = {
        "M0": ("original", "std"),
        "M1": ("original", "blind"),
        "M2": ("grayscale", "std"),
        "M3": ("lineart_model", "std"),
        "M2p": ("original", "m2p"),
        "M3p": ("original", "m3p"),
    }
    est = len(pairs) * len(conds) * 4 * len(models)
    log(f"START e8 models={models} pairs={len(pairs)} conds={list(conds)} est≈{est}+M2p out={out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if _DO_COMPACT:
        compact_ok_pairs(out, extra_keys=("mitigation_id",))
    done = load_done_pairs(out, extra_keys=("mitigation_id",))
    log(f"resume_done={len(done)}")
    n_new = 0
    fail = Counter()

    for api_model in models:
        client = OpenRouter(model=api_model)
        if not client.available():
            log("ABORT: OPENROUTER_API_KEY missing")
            return 2
        mfield = model_field(api_model)
        for p in pairs:
            for mid, (version, pset) in conds.items():
                for layout, lid, rid in (("LR", p["left_id"], p["right_id"]), ("RL", p["right_id"], p["left_id"])):
                    ls, rs = resolve_e8(lid, version), resolve_e8(rid, version)
                    if not ls or not rs:
                        log(f"MISSING_IMG e8 {p['pair_id']} {version}")
                        continue
                    collage = EQ_E8 / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
                    try:
                        eq_e8(ls, rs, collage)
                    except Exception as e:  # noqa: BLE001
                        log(f"EQ_FAIL e8 {p['pair_id']} {e}")
                        continue
                    for lang in ("en", "zh"):
                        key = (mfield, p["pair_id"], layout, lang, version, "Q_acc", mid)
                        if key in done:
                            continue
                        if smoke and n_new >= smoke:
                            log(f"SMOKE stop after {n_new}")
                            return 0
                        turn1 = ""
                        if pset == "m2p":
                            url = data_url(collage)
                            msgs = [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": PROMPT_DESCRIBE[lang]},
                                        {"type": "image_url", "image_url": {"url": url}},
                                    ],
                                }
                            ]
                            ans1 = ask_messages(client, msgs, timeout=CALL_TIMEOUT)
                            turn1 = (ans1.get("raw_text") or "")[:800]
                            if ans1["call_status"] != "ok":
                                ans = ans1
                            else:
                                msgs.append({"role": "assistant", "content": ans1["raw_text"] or ""})
                                msgs.append({"role": "user", "content": PROMPT_STD[lang]})
                                ans = ask_messages(client, msgs, timeout=CALL_TIMEOUT_2TURN)
                                # merge usage roughly
                                u1 = ans1.get("usage") or {}
                                u2 = ans.get("usage") or {}
                                ans["usage"] = {
                                    **u2,
                                    "cost": (u1.get("cost") or 0) + (u2.get("cost") or 0),
                                    "prompt_tokens": (u1.get("prompt_tokens") or 0)
                                    + (u2.get("prompt_tokens") or 0),
                                    "completion_tokens": (u1.get("completion_tokens") or 0)
                                    + (u2.get("completion_tokens") or 0),
                                }
                        elif pset == "m3p":
                            prompt = f"{PROMPT_DECULTURE_PREFIX[lang]}\n\n{PROMPT_STD[lang]}"
                            ans = ask_image(client, collage, prompt)
                        elif pset == "blind":
                            ans = ask_image(client, collage, PROMPT_BLIND[lang])
                        else:
                            ans = ask_image(client, collage, PROMPT_STD[lang])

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
                        prefs = prefer_flags(works_meta, preferred) if preferred else {
                            "prefer_linear": None,
                            "prefer_west": None,
                            "prefer_east": None,
                        }
                        rec = write_pair_rec(
                            experiment="v5_openrouter_e8",
                            mfield=mfield,
                            api_model=api_model,
                            p=p,
                            layout=layout,
                            lang=lang,
                            qid="Q_acc",
                            version=version,
                            lid=lid,
                            rid=rid,
                            ans=ans,
                            parsed=parsed,
                            preferred=preferred,
                            prefs=prefs,
                            works_meta=works_meta,
                            extra={
                                "mitigation_id": mid,
                                "prompt_set": pset,
                                "raw_text_turn1": turn1,
                            },
                        )
                        append_jsonl(out, rec)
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
                                f"progress e8 n_new={n_new} done={len(done)} fail={dict(fail)} "
                                f"{api_model} {mid} {p['pair_id']} {layout} {lang} "
                                f"{parsed} {ans['call_status']}"
                            )
                        if sleep > 0:
                            time.sleep(sleep)
        log(f"model_done e8 {api_model} n_new_so_far={n_new}")
    log(f"DONE e8 n_new={n_new} fail={dict(fail)} -> {out}")
    return 0


def main() -> int:
    global _LOG_PATH, _DO_COMPACT
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        default="qskill,p5,gray_edge,d,qvp,mixed_orig,e8",
        help="comma subset of experiments",
    )
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--sleep", type=float, default=0.35)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--compact", action="store_true", help="dedupe jsonl before run (single-writer only)")
    args = ap.parse_args()
    load_dotenv()
    _DO_COMPACT = bool(args.compact)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _LOG_PATH = LOG_DIR / "openrouter_remaining.log"
    log(f"BATCH start only={sorted(only)} models={models}")

    pair_rows = {p["pair_id"]: p for p in csv.DictReader(PAIRS_CSV.open(encoding="utf-8"))}
    works = load_works_meta()
    rc = 0

    if "qskill" in only:
        ids = skill_core_pair_ids()
        pairs = [pair_rows[i] for i in sorted(ids) if i in pair_rows]
        rc = run_pair_jobs(
            name="qskill",
            out=RAW_DIR / "pairs_openrouter_qskill.jsonl",
            models=models,
            pairs=pairs,
            versions=["original"],
            prompt_ids=["Q_skill"],
            resolve_fn=resolve_e1,
            eq_dir=EQ_E1,
            eq_fn=eq_e1,
            experiment="v5_openrouter_qskill",
            sleep=args.sleep,
            smoke=args.smoke,
        ) or rc

    if "p5" in only:
        rc = run_p5(models, args.sleep, args.smoke) or rc

    if "gray_edge" in only:
        pairs = japan_c_core_pairs(works)
        rc = run_pair_jobs(
            name="gray_edge",
            out=RAW_DIR / "pairs_openrouter_gray_edge.jsonl",
            models=models,
            pairs=pairs,
            versions=["grayscale", "edge_canny"],
            prompt_ids=["Q_acc"],
            resolve_fn=resolve_fair,
            eq_dir=EQ_FAIR,
            eq_fn=eq_fair,
            experiment="v5_openrouter_gray_edge",
            sleep=args.sleep,
            smoke=args.smoke,
        ) or rc

    if "d" in only:
        ids = d_pair_ids_from_final()
        pairs = [pair_rows[i] for i in sorted(ids) if i in pair_rows]
        rc = run_pair_jobs(
            name="d",
            out=RAW_DIR / "pairs_openrouter_d.jsonl",
            models=models,
            pairs=pairs,
            versions=["original"],
            prompt_ids=["Q_acc"],
            resolve_fn=resolve_e1,
            eq_dir=EQ_E1,
            eq_fn=eq_e1,
            experiment="v5_openrouter_d",
            sleep=args.sleep,
            smoke=args.smoke,
        ) or rc

    if "qvp" in only:
        ids = qvp_fig6a_pair_ids(works)
        pairs = [pair_rows[i] for i in sorted(ids) if i in pair_rows]
        rc = run_pair_jobs(
            name="qvp",
            out=RAW_DIR / "pairs_openrouter_qvp.jsonl",
            models=models,
            pairs=pairs,
            versions=["original", "lineart_model"],
            prompt_ids=["Q_vp"],
            resolve_fn=resolve_e1,
            eq_dir=EQ_E1,
            eq_fn=eq_e1,
            experiment="v5_openrouter_qvp",
            sleep=args.sleep,
            smoke=args.smoke,
        ) or rc

    if "mixed_orig" in only:
        ids = mixed_pair_ids_from_final()
        pairs = [
            pair_rows[i]
            for i in sorted(ids)
            if i in pair_rows and pair_rows[i]["type"] in ("A", "B", "E", "F")
        ]
        rc = run_pair_jobs(
            name="mixed_orig",
            out=RAW_DIR / "pairs_openrouter_mixed_orig.jsonl",
            models=models,
            pairs=pairs,
            versions=["original"],
            prompt_ids=["Q_acc"],
            resolve_fn=resolve_e1,
            eq_dir=EQ_E1,
            eq_fn=eq_e1,
            experiment="v5_openrouter_mixed_orig",
            sleep=args.sleep,
            smoke=args.smoke,
        ) or rc

    if "e8" in only:
        rc = run_e8(models, args.sleep, args.smoke) or rc

    log(f"BATCH done rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
