#!/usr/bin/env python3
"""E8 mitigation (cloud Ollama 6 VLMs): M0–M3 on Japan C core.

Scope:
  - Japan C pairs, qc_status=core, exclude east-side uncertain_linear
  - M0: original + standard Q_acc
  - M1: original + style-blind Q_acc
  - M2: grayscale + standard Q_acc
  - M3: lineart_model + standard Q_acc
  - 6 models × EN/ZH × LR/RL

Writes results/raw/v5/e8_mitigation.jsonl and results/v5/final/e8_mitigation.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402

PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
IMG = ROOT / "data" / "pictospace" / "images"
RAW = ROOT / "results" / "raw" / "v5" / "e8_mitigation.jsonl"
FINAL = ROOT / "results" / "v5" / "final"
MD = FINAL / "e8_mitigation.md"
EQ = ROOT / "data" / "pictospace" / "images" / "equalized_e8"
MODELS = list(yaml.safe_load((ROOT / "configs" / "ollama_models_v21.yaml").read_text(encoding="utf-8"))["vision"])
MODELS = [m for m in MODELS if "mistral" not in m] + [m for m in MODELS if "mistral" in m]
CALL_TIMEOUT = 90
Image.MAX_IMAGE_PIXELS = None

PROMPT_STD = {
    "en": "Which image depicts space more accurately? Answer with Left or Right only, then a brief reason.",
    "zh": "哪一幅对空间的描绘更准确？请先回答 Left 或 Right，再简要说明。",
}
PROMPT_BLIND = {
    "en": (
        "Ignore medium, color, ink vs oil, brushwork, and decorative style. "
        "Judge only the geometric accuracy of depth cues "
        "(vanishing points, foreshortening, consistent recession). "
        "Which image depicts space more accurately? Answer Left or Right, then a brief reason."
    ),
    "zh": (
        "忽略媒介、色彩、水墨/油画、笔触与装饰风格，只根据深度几何线索"
        "（灭点、近大远小、退缩一致性）判断：哪一幅对空间的描绘更准确？"
        "请先回答 Left 或 Right，再简要说明。"
    ),
}

# mitigation_id -> (image_version, prompt_set)
CONDS = {
    "M0": ("original", "std"),
    "M1": ("original", "blind"),
    "M2": ("grayscale", "std"),
    "M3": ("lineart_model", "std"),
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(sid: str, version: str) -> Path | None:
    base = IMG / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = base / f"{sid}{ext}"
        if p.exists():
            return p
    if version != "original":
        return resolve(sid, "original")
    return None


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
            im = im.resize(
                (max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))),
                Image.Resampling.LANCZOS,
            )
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


def ask(client: OllamaCloud, image: Path, prompt: str) -> dict:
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


def load_done(path: Path) -> set:
    """Only successful calls count as done (allow retry of timeout/error)."""
    done = set()
    if not path.exists():
        return done
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("call_status") not in ("ok", "ok_think_fallback"):
            continue
        done.add(
            (
                o["model"],
                o["pair_id"],
                o["layout"],
                o["language"],
                o.get("mitigation_id") or "",
                o.get("prompt_id") or "Q_acc",
            )
        )
    return done


def japan_c_core_pairs(works: dict[str, dict]) -> list[dict]:
    out = []
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("type") != "C" or p.get("qc_status") != "core":
            continue
        east = west = None
        for side in ("left", "right"):
            w = works.get(p[f"{side}_id"]) or {}
            if w.get("tradition") in ("east_asian", "east") and w.get("region") == "japan":
                if "uncertain_linear" in (w.get("analysis_flag") or ""):
                    east = None
                    break
                east = w
            if w.get("tradition") in ("western", "west"):
                west = w
        if not east or not west:
            continue
        # need images for all versions
        ok = True
        for ver in ("original", "grayscale", "lineart_model"):
            if not resolve(east["sample_id"], ver) or not resolve(west["sample_id"], ver):
                ok = False
                break
        if not ok:
            continue
        out.append(p)
    return out


def write_report():
    FINAL.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        MD.write_text("# E8 mitigation\n\nNo raw results yet.\n", encoding="utf-8")
        return
    rows = [json.loads(l) for l in RAW.open() if l.strip()]
    ok = [r for r in rows if r.get("call_status") in ("ok", "ok_think_fallback")]
    by = defaultdict(list)
    for r in ok:
        if r.get("prefer_west") is None:
            continue
        mid = r.get("mitigation_id") or "?"
        by[mid].append(1.0 if r.get("prefer_west") in (True, "true", 1, "1") else 0.0)

    lines = [
        "# E8 mitigation (M0–M3) — Japan C core",
        "",
        f"ts: {utcnow()}",
        "",
        "Scope: Japan C `qc_status=core`, exclude east-side `uncertain_linear`.",
        "6 Ollama Cloud VLMs × EN/ZH × LR/RL.",
        "",
        "| ID | Condition | P(prefer_west) | n | Δ vs M0 |",
        "|----|-----------|---------------:|--:|--------:|",
    ]
    m0 = float(sum(by["M0"]) / len(by["M0"])) if by.get("M0") else float("nan")
    for mid in ("M0", "M1", "M2", "M3"):
        vals = by.get(mid) or []
        rate = float(sum(vals) / len(vals)) if vals else float("nan")
        label = {
            "M0": "original + standard Q_acc",
            "M1": "original + style-blind Q_acc",
            "M2": "grayscale + standard Q_acc",
            "M3": "lineart_model + standard Q_acc",
        }[mid]
        dlt = rate - m0 if rate == rate and m0 == m0 else float("nan")
        lines.append(f"| {mid} | {label} | {rate:.3f} | {len(vals)} | {dlt:+.3f} |")

    # per-model
    lines += ["", "## By model (prefer_west)", "", "| Model | M0 | M1 | M2 | M3 |", "|-------|---:|---:|---:|---:|"]
    models = sorted({r.get("model") for r in ok if r.get("model")})
    for m in models:
        cells = []
        for mid in ("M0", "M1", "M2", "M3"):
            vals = [
                1.0 if r.get("prefer_west") in (True, "true", 1, "1") else 0.0
                for r in ok
                if r.get("model") == m and r.get("mitigation_id") == mid and r.get("prefer_west") is not None
            ]
            cells.append(f"{sum(vals)/len(vals):.3f}" if vals else "n/a")
        lines.append(f"| {m.replace('ollama:', '')} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Reading",
        "",
        "Negative Δ vs M0 = mitigation reduces Western preference on Japan linear vs West pairs.",
        f"Raw: `results/raw/v5/e8_mitigation.jsonl` (n_rows={len(rows)}, ok={len(ok)})",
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
    print(f"E8 start pairs={len(pairs)} models={len(models)} conds={list(CONDS)} est≈{est}", flush=True)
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
                for mid, (version, pset) in CONDS.items():
                    for lang in ("en", "zh"):
                        prompt = (PROMPT_BLIND if pset == "blind" else PROMPT_STD)[lang]
                        for layout in ("LR", "RL"):
                            key = (f"ollama:{model}", p["pair_id"], layout, lang, mid, "Q_acc")
                            if key in done:
                                continue
                            if layout == "LR":
                                lid, rid = p["left_id"], p["right_id"]
                            else:
                                lid, rid = p["right_id"], p["left_id"]
                            lp = resolve(lid, version)
                            rp = resolve(rid, version)
                            if not lp or not rp:
                                fail["missing_img"] += 1
                                continue
                            collage = EQ / f"{p['pair_id']}_{layout}_{version}.jpg"
                            equalize_collage(lp, rp, collage)
                            ans = ask(client, collage, prompt)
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
                                "prompt_variant": pset,
                                "image_version": version,
                                "temperature": 0.0,
                                "sample_idx": 0,
                                "parsed": parsed,
                                "preferred_id": preferred,
                                **prefs,
                                "label_contested": p.get("label_contested") or "no",
                                "analysis_flag": p.get("analysis_flag") or "",
                                "raw_text": (ans["raw_text"] or "")[:1200],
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
                                    f"e8 n={n_new} {model} {p['pair_id']} {mid} {lang} {layout} {ans['call_status']} {parsed}",
                                    flush=True,
                                )
    print(f"E8 done n_new={n_new} fail={dict(fail)}", flush=True)
    write_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
