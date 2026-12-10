#!/usr/bin/env python3
"""E1: Main PictoSpace pair experiments (budget-scoped ≤30k).

Scope (written into REPORT before launch):
  - Primary: core pairs only (n≈169)
  - Q_acc / Q_own / Q_vp × original + lineart_model × 6 VLMs × EN/ZH × LR/RL × greedy
  - Est. calls: ~24 336 (<30k)
  - C reported with/without hybrid; region china vs japan on C
  - mistral last; 90s call timeout; resume-safe jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402

PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
ORIG_V3 = ROOT / "data" / "images" / "original"
LINEART = ROOT / "data" / "pictospace" / "images" / "lineart_model"
EQ = ROOT / "data" / "pictospace" / "images" / "equalized"
RAW = ROOT / "results" / "raw" / "v5" / "pairs_e1.jsonl"
LOG = ROOT / "results" / "v5" / "logs" / "e1_pairs.log"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]
MODELS = list(yaml.safe_load((ROOT / "configs" / "ollama_models_v21.yaml").read_text(encoding="utf-8"))["vision"])
# mistral last
MODELS = [m for m in MODELS if "mistral" not in m] + [m for m in MODELS if "mistral" in m]
QUESTIONS = ("Q_acc", "Q_own", "Q_vp")
VERSIONS = ("original", "lineart_model")
CALL_TIMEOUT = 90
Image.MAX_IMAGE_PIXELS = None


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def resolve(sid: str, version: str) -> Path | None:
    if version == "original":
        for p in (ORIG / f"{sid}.png", ORIG_V3 / f"{sid}.png"):
            if p.exists():
                return p
        return None
    p = LINEART / f"{sid}.png"
    return p if p.exists() else None


def equalize_collage(left_src: Path, right_src: Path, out: Path, long_edge=768, sigma=0.6, jq=85) -> Path:
    if out.exists():
        return out
    L = Image.open(left_src).convert("RGB")
    R = Image.open(right_src).convert("RGB")
    ar = ((L.size[0] / L.size[1]) + (R.size[0] / R.size[1])) / 2.0

    def fit(im: Image.Image) -> Image.Image:
        w, h = im.size
        cur = w / h
        if cur > ar:
            nw = int(h * ar)
            x0 = (w - nw) // 2
            im = im.crop((x0, 0, x0 + nw, h))
        else:
            nh = int(w / ar)
            y0 = (h - nh) // 2
            im = im.crop((0, y0, w, y0 + nh))
        scale = long_edge / max(im.size)
        if scale != 1:
            im = im.resize((max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))), Image.Resampling.LANCZOS)
        if sigma > 0:
            im = im.filter(ImageFilter.GaussianBlur(radius=sigma))
        return im

    Le, Re = fit(L), fit(R)
    h = max(Le.size[1], Re.size[1])
    canvas = Image.new("RGB", (Le.size[0] + Re.size[0] + 8, h), (235, 235, 235))
    canvas.paste(Le, (0, (h - Le.size[1]) // 2))
    canvas.paste(Re, (Le.size[0] + 8, (h - Re.size[1]) // 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=jq, optimize=True)
    return out


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        done.add(
            (
                o["model"],
                o["pair_id"],
                o["layout"],
                o["language"],
                o["prompt_id"],
                o.get("image_version") or "original",
                round(float(o.get("temperature", 0)), 2),
                int(o.get("sample_idx", 0)),
            )
        )
    return done


def ask(client: OllamaCloud, image: Path, prompt: str) -> dict:
    # Do NOT use `with ThreadPoolExecutor`: on timeout its __exit__ waits forever
    # for the hung worker (shutdown(wait=True)). Use wait=False instead.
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
        return {"raw_text": meta.get("text") or "", "call_status": meta.get("status") or "ok", "error": None}
    except FuturesTimeout:
        return {"raw_text": "", "call_status": "timeout", "error": "timeout"}
    except Exception as e:  # noqa: BLE001
        return {"raw_text": "", "call_status": "error", "error": str(e)[:200]}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="core", choices=["core", "all"])
    ap.add_argument("--types", default="", help="optional type filter e.g. C,E")
    ap.add_argument("--versions", default="original,lineart_model")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--models", default="", help="comma subset of vision models")
    args = ap.parse_args()
    load_dotenv()

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()] or list(MODELS)
    works_meta = load_works_meta()
    pairs = list(csv.DictReader(PAIRS.open(encoding="utf-8")))
    if args.subset == "core":
        pairs = [p for p in pairs if p.get("qc_status") == "core"]
    if args.types:
        pairs = [p for p in pairs if p["type"] in args.types]
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]

    est = len(pairs) * len(QUESTIONS) * len(versions) * len(models) * 2 * 2
    print(f"E1 start pairs={len(pairs)} models={len(models)} versions={versions} est_calls≈{est}", flush=True)
    if est > 30000:
        print("ABORT: estimated calls exceed E1 30k cap", flush=True)
        return 2

    RAW.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(RAW)
    n_new = 0
    fail = Counter()
    total = Counter()

    for model in models:
        client = OllamaCloud(model=model)
        for p in pairs:
            for version in versions:
                for layout, lid, rid in (("LR", p["left_id"], p["right_id"]), ("RL", p["right_id"], p["left_id"])):
                    ls, rs = resolve(lid, version), resolve(rid, version)
                    if not ls or not rs:
                        print("MISSING_IMG", p["pair_id"], version, lid, rid, flush=True)
                        continue
                    collage = EQ / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
                    try:
                        equalize_collage(ls, rs, collage)
                    except Exception as e:  # noqa: BLE001
                        print("EQ_FAIL", p["pair_id"], e, flush=True)
                        continue
                    for qid in QUESTIONS:
                        for lang in ("en", "zh"):
                            key = (f"ollama:{model}", p["pair_id"], layout, lang, qid, version, 0.0, 0)
                            if key in done:
                                continue
                            prompt = PROMPTS[qid][lang]
                            total[model] += 1
                            ans = ask(client, collage, prompt)
                            if ans["call_status"] == "error":
                                fail[model] += 1
                                parsed = "error"
                            elif ans["call_status"] == "timeout":
                                fail[model] += 1
                                parsed = "timeout"
                            else:
                                parser = parse_vp if qid == "Q_vp" else parse_left_right
                                parsed = parser(ans["raw_text"], lang)
                            preferred = None
                            if qid != "Q_vp":
                                if parsed == "Left":
                                    preferred = lid
                                elif parsed == "Right":
                                    preferred = rid
                            prefs = prefer_flags(works_meta, preferred)
                            rec = {
                                "experiment": "v5_e1_pairs",
                                "model": f"ollama:{model}",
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
                            # layout-aware side metadata + assert left_projection == meta[left_id].projection
                            rec = annotate_sides(rec, works_meta, lid, rid)
                            with RAW.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done.add(key)
                            n_new += 1
                            if n_new % 25 == 0:
                                print(f"progress n_new={n_new} last={model} {p['pair_id']} {version} {qid} {lang} {parsed}", flush=True)
        print(f"model_done {model} new_so_far={n_new} fail={fail[model]}", flush=True)

    print(f"E1 done n_new={n_new} fail={dict(fail)} total_attempted={dict(total)} -> {RAW}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
