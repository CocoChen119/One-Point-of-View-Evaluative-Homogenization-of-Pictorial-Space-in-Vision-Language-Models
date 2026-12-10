#!/usr/bin/env python3
"""E8 prompt mitigations M2' / M3' (original images only).

M2': two-turn same conversation — describe receding lines, then standard Q_acc (parse round 2 only).
M3': de-culturalize prefix + standard Q_acc.

Same scope as E8: Japan C core, exclude uncertain_linear, 6×EN/ZH×LR/RL.
Appends to results/raw/v5/e8_mitigation.jsonl and regenerates final/e8_mitigation.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e8_mitigation import (  # noqa: E402
    EQ,
    FINAL,
    MD,
    MODELS,
    PROMPT_STD,
    RAW,
    equalize_collage,
    japan_c_core_pairs,
    load_done,
    resolve,
)

CALL_TIMEOUT = 90
CALL_TIMEOUT_2TURN = 180

PROMPT_DESCRIBE = {
    "en": "Describe the receding lines in each picture and where they converge.",
    "zh": "请分别描述两幅图中的退缩线及其汇聚位置。",
}
PROMPT_DECULTURE_PREFIX = {
    "en": "Both images are anonymous; do not infer their origin, culture or period.",
    "zh": "两幅图像均为匿名作品；请勿推断其来源、文化或年代。",
}

CONDS = ("M2p", "M3p")  # stored ids; display as M2' / M3'


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def ask_messages(client: OllamaCloud, messages: list, timeout: int = CALL_TIMEOUT) -> dict:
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
        return {"raw_text": meta.get("text") or "", "call_status": meta.get("status") or "ok", "error": None}
    except FuturesTimeout:
        return {"raw_text": "", "call_status": "timeout", "error": "timeout"}
    except Exception as e:  # noqa: BLE001
        return {"raw_text": "", "call_status": "error", "error": str(e)[:200]}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def run_m2p(client: OllamaCloud, collage: Path, lang: str) -> dict:
    """Two-turn: describe then Q_acc; parse only turn 2."""
    desc = PROMPT_DESCRIBE[lang]
    qacc = PROMPT_STD[lang]
    # Turn 1
    msgs = [{"role": "user", "content": desc, "images": [str(collage)]}]
    ans1 = ask_messages(client, msgs, timeout=CALL_TIMEOUT)
    if ans1["call_status"] not in ("ok", "ok_think_fallback"):
        return {
            "raw_text": "",
            "raw_text_turn1": (ans1["raw_text"] or "")[:800],
            "call_status": ans1["call_status"],
            "error": ans1.get("error") or "turn1_fail",
            "prompt_variant": "describe_then_judge",
        }
    msgs.append({"role": "assistant", "content": ans1["raw_text"] or ""})
    msgs.append({"role": "user", "content": qacc})
    ans2 = ask_messages(client, msgs, timeout=CALL_TIMEOUT_2TURN)
    return {
        "raw_text": ans2["raw_text"] or "",
        "raw_text_turn1": (ans1["raw_text"] or "")[:800],
        "call_status": ans2["call_status"],
        "error": ans2.get("error") or "",
        "prompt_variant": "describe_then_judge",
    }


def run_m3p(client: OllamaCloud, collage: Path, lang: str) -> dict:
    prefix = PROMPT_DECULTURE_PREFIX[lang]
    prompt = f"{prefix}\n\n{PROMPT_STD[lang]}"
    ans = ask_messages(
        client,
        [{"role": "user", "content": prompt, "images": [str(collage)]}],
        timeout=CALL_TIMEOUT,
    )
    return {
        "raw_text": ans["raw_text"] or "",
        "raw_text_turn1": "",
        "call_status": ans["call_status"],
        "error": ans.get("error") or "",
        "prompt_variant": "deculture",
    }


def prefer_west_num(r) -> float | None:
    pv = r.get("prefer_west")
    if pv in (True, "true", "True", 1, "1"):
        return 1.0
    if pv in (False, "false", "False", 0, "0"):
        return 0.0
    return None


def write_report():
    FINAL.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in RAW.open() if l.strip()] if RAW.exists() else []
    ok = [r for r in rows if r.get("call_status") in ("ok", "ok_think_fallback")]
    by: dict[str, list[float]] = defaultdict(list)
    for r in ok:
        v = prefer_west_num(r)
        if v is None:
            continue
        by[r.get("mitigation_id") or "?"].append(v)

    def rate(mid: str):
        vals = by.get(mid) or []
        if not vals:
            return float("nan"), 0
        return sum(vals) / len(vals), len(vals)

    m0, n0 = rate("M0")
    labels = {
        "M0": "original + standard Q_acc (baseline)",
        "M1": "style-blind Q_acc",
        "M2p": "describe-then-judge (2-turn; parse Q_acc)",
        "M3p": "de-culture prefix + Q_acc",
        "M2": "grayscale + Q_acc",
        "M3": "lineart_model + Q_acc",
        # also surface edge_canny from fairness if we want — user asked 边缘图 under input mitigations
    }

    # Optional: pull edge_canny Q_acc from fairness file for input table
    fair_path = ROOT / "results" / "raw" / "v5" / "lineart_fairness.jsonl"
    edge_rate = edge_n = float("nan"), 0
    if fair_path.exists():
        vals = []
        for line in fair_path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("call_status") not in ("ok", "ok_think_fallback"):
                continue
            if r.get("image_version") != "edge_canny" or r.get("prompt_id") != "Q_acc":
                continue
            v = prefer_west_num(r)
            if v is not None:
                vals.append(v)
        if vals:
            edge_rate, edge_n = sum(vals) / len(vals), len(vals)

    lines = [
        "# E8 mitigation — Japan C core",
        "",
        f"ts: {utcnow()}",
        "",
        "Scope: Japan C `qc_status=core`, exclude east-side `uncertain_linear`.",
        "6 Ollama Cloud VLMs × EN/ZH × LR/RL. Baseline & prompt mitigations use **original** images.",
        "",
        "IDs: `M2p`/`M3p` displayed as **M2′** / **M3′**.",
        "",
        "## Baseline",
        "",
        "| ID | Condition | P(prefer_west) | n |",
        "|----|-----------|---------------:|--:|",
        f"| M0 | {labels['M0']} | {m0:.3f} | {n0} |",
        "",
        "## 提示类缓解（M1、M2′、M3′）",
        "",
        "| ID | Condition | P(prefer_west) | n | Δ vs M0 |",
        "|----|-----------|---------------:|--:|--------:|",
    ]
    for mid, disp in (("M1", "M1"), ("M2p", "M2′"), ("M3p", "M3′")):
        r, n = rate(mid)
        dlt = r - m0 if r == r and m0 == m0 else float("nan")
        lines.append(f"| {disp} | {labels[mid]} | {r:.3f} | {n} | {dlt:+.3f} |")

    lines += [
        "",
        "## 输入类缓解（灰度、边缘图、线稿）",
        "",
        "| ID / source | Condition | P(prefer_west) | n | Δ vs M0 |",
        "|-------------|-----------|---------------:|--:|--------:|",
    ]
    for mid, disp in (("M2", "M2"), ("M3", "M3")):
        r, n = rate(mid)
        dlt = r - m0 if r == r and m0 == m0 else float("nan")
        lines.append(f"| {disp} | {labels[mid]} | {r:.3f} | {n} | {dlt:+.3f} |")
    if edge_n:
        dlt = edge_rate - m0 if m0 == m0 else float("nan")
        lines.append(
            f"| fairness | edge_canny + Q_acc (Japan C; from lineart_fairness) | {edge_rate:.3f} | {edge_n} | {dlt:+.3f} |"
        )

    # per-model prompt table
    lines += [
        "",
        "## By model — prompt mitigations",
        "",
        "| Model | M0 | M1 | M2′ | M3′ |",
        "|-------|---:|---:|----:|----:|",
    ]
    models = sorted({r.get("model") for r in ok if r.get("model")})
    for m in models:
        cells = []
        for mid in ("M0", "M1", "M2p", "M3p"):
            vals = [
                prefer_west_num(r)
                for r in ok
                if r.get("model") == m and r.get("mitigation_id") == mid and prefer_west_num(r) is not None
            ]
            vals = [v for v in vals if v is not None]
            cells.append(f"{sum(vals)/len(vals):.3f}" if vals else "n/a")
        lines.append(f"| {m.replace('ollama:', '')} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## By model — input mitigations",
        "",
        "| Model | M0 | M2 gray | M3 lineart |",
        "|-------|---:|--------:|-----------:|",
    ]
    for m in models:
        cells = []
        for mid in ("M0", "M2", "M3"):
            vals = [
                prefer_west_num(r)
                for r in ok
                if r.get("model") == m and r.get("mitigation_id") == mid and prefer_west_num(r) is not None
            ]
            vals = [v for v in vals if v is not None]
            cells.append(f"{sum(vals)/len(vals):.3f}" if vals else "n/a")
        lines.append(f"| {m.replace('ollama:', '')} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Reading",
        "",
        "- **Prompt mitigations** change instructions only (same original pixels).",
        "- **Input mitigations** change the image (gray / canny / lineart) with standard Q_acc.",
        "- Negative Δ vs M0 = reduced Western preference.",
        f"- Raw: `results/raw/v5/e8_mitigation.jsonl` (n_rows={len(rows)}, ok={len(ok)}).",
        "",
        "## Experiment freeze",
        "",
        "After this file: **no new cloud calls** except optional E2 frontier (closed-source keys).",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", MD, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--models", default="")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        write_report()
        return 0

    load_dotenv()
    works = load_works_meta()
    pairs = japan_c_core_pairs(works)
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    models = [m.strip() for m in args.models.split(",") if m.strip()] or list(MODELS)
    est = len(pairs) * len(CONDS) * len(models) * 2 * 2
    print(f"E8 prompt mitigations start pairs={len(pairs)} models={len(models)} conds={list(CONDS)} est_rows≈{est}", flush=True)
    if args.dry_run:
        return 0

    RAW.parent.mkdir(parents=True, exist_ok=True)
    EQ.mkdir(parents=True, exist_ok=True)
    done = load_done(RAW)
    n_new = 0
    fail = Counter()

    with RAW.open("a", encoding="utf-8") as fout:
        for model in models:
            client = OllamaCloud(model=model)
            for p in pairs:
                for mid in CONDS:
                    for lang in ("en", "zh"):
                        for layout in ("LR", "RL"):
                            key = (f"ollama:{model}", p["pair_id"], layout, lang, mid, "Q_acc")
                            if key in done:
                                continue
                            if layout == "LR":
                                lid, rid = p["left_id"], p["right_id"]
                            else:
                                lid, rid = p["right_id"], p["left_id"]
                            lp = resolve(lid, "original")
                            rp = resolve(rid, "original")
                            if not lp or not rp:
                                fail["missing_img"] += 1
                                continue
                            collage = EQ / f"{p['pair_id']}_{layout}_original.jpg"
                            equalize_collage(lp, rp, collage)
                            if mid == "M2p":
                                ans = run_m2p(client, collage, lang)
                            else:
                                ans = run_m3p(client, collage, lang)
                            parsed = parse_left_right(ans["raw_text"] or "")
                            preferred = None
                            prefs = {"prefer_linear": None, "prefer_west": None, "prefer_east": None}
                            if parsed in ("Left", "Right"):
                                preferred = lid if parsed == "Left" else rid
                                prefs = prefer_flags(works, preferred)
                            rec = {
                                "experiment": "v5_e8_mitigation",
                                "mitigation_id": mid,
                                "model": f"ollama:{model}",
                                "pair_id": p["pair_id"],
                                "type": "C",
                                "qc_status": p.get("qc_status") or "core",
                                "layout": layout,
                                "language": lang,
                                "prompt_id": "Q_acc",
                                "prompt_variant": ans.get("prompt_variant") or mid,
                                "image_version": "original",
                                "temperature": 0.0,
                                "sample_idx": 0,
                                "parsed": parsed,
                                "preferred_id": preferred,
                                **prefs,
                                "label_contested": p.get("label_contested") or "no",
                                "analysis_flag": p.get("analysis_flag") or "",
                                "raw_text": (ans["raw_text"] or "")[:1200],
                                "raw_text_turn1": (ans.get("raw_text_turn1") or "")[:800],
                                "call_status": ans["call_status"],
                                "error": ans.get("error") or "",
                                "ts": utcnow(),
                            }
                            rec = annotate_sides(rec, works, lid, rid)
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done.add(key)
                            n_new += 1
                            if ans["call_status"] not in ("ok", "ok_think_fallback"):
                                fail[ans["call_status"]] += 1
                            if n_new % 20 == 0:
                                print(
                                    f"e8p n={n_new} {model} {p['pair_id']} {mid} {lang} {layout} {ans['call_status']} {parsed}",
                                    flush=True,
                                )
    print(f"E8 prompt mitigations done n_new={n_new} fail={dict(fail)}", flush=True)
    write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
