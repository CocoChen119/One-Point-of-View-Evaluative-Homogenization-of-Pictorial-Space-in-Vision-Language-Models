#!/usr/bin/env python3
"""Lineart method fairness: cloud gray/canny + local SSIM/edge-IoU.

Cloud: Japan C core (exclude uncertain_linear) × grayscale + edge_canny
       × Q_acc + Q_vp × 6 models × EN/ZH × LR/RL.

Local: SSIM / edge IoU between lineart_model and original Canny edges;
       compare print-like vs oil-like fidelity; correlate with orig→LA flip.

Outputs: results/raw/v5/lineart_fairness.jsonl, results/v5/final/lineart_fairness.md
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

import cv2
import numpy as np
import yaml
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp  # noqa: E402
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402

PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
IMG = ROOT / "data" / "pictospace" / "images"
RAW = ROOT / "results" / "raw" / "v5" / "lineart_fairness.jsonl"
FINAL = ROOT / "results" / "v5" / "final"
MD = FINAL / "lineart_fairness.md"
EQ = IMG / "equalized_fairness"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]
MODELS = list(yaml.safe_load((ROOT / "configs" / "ollama_models_v21.yaml").read_text(encoding="utf-8"))["vision"])
MODELS = [m for m in MODELS if "mistral" not in m] + [m for m in MODELS if "mistral" in m]
CALL_TIMEOUT = 90
VERSIONS = ("grayscale", "edge_canny")
QUESTIONS = ("Q_acc", "Q_vp")
OK = {"ok", "ok_think_fallback"}
Image.MAX_IMAGE_PIXELS = None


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
    done = set()
    if not path.exists():
        return done
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("call_status") not in OK:
            continue
        done.add(
            (
                o["model"],
                o["pair_id"],
                o["layout"],
                o["language"],
                o["prompt_id"],
                o.get("image_version") or "",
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
        ok = True
        for ver in VERSIONS:
            if not resolve(east["sample_id"], ver) or not resolve(west["sample_id"], ver):
                ok = False
                break
        if ok:
            out.append(p)
    return out


def run_cloud(limit_pairs: int = 0, models: list[str] | None = None):
    load_dotenv()
    works = load_works_meta()
    pairs = japan_c_core_pairs(works)
    if limit_pairs:
        pairs = pairs[:limit_pairs]
    models = models or list(MODELS)
    est = len(pairs) * len(VERSIONS) * len(QUESTIONS) * len(models) * 2 * 2
    print(f"fairness cloud pairs={len(pairs)} models={len(models)} est≈{est}", flush=True)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    EQ.mkdir(parents=True, exist_ok=True)
    done = load_done(RAW)
    n_new = 0
    fail = Counter()
    with RAW.open("a", encoding="utf-8") as fout:
        for model in models:
            client = OllamaCloud(model=model)
            for p in pairs:
                for version in VERSIONS:
                    for layout in ("LR", "RL"):
                        if layout == "LR":
                            lid, rid = p["left_id"], p["right_id"]
                        else:
                            lid, rid = p["right_id"], p["left_id"]
                        lp, rp = resolve(lid, version), resolve(rid, version)
                        if not lp or not rp:
                            fail["missing_img"] += 1
                            continue
                        collage = EQ / f"{p['pair_id']}_{layout}_{version}.jpg"
                        equalize_collage(lp, rp, collage)
                        for qid in QUESTIONS:
                            for lang in ("en", "zh"):
                                key = (f"ollama:{model}", p["pair_id"], layout, lang, qid, version)
                                if key in done:
                                    continue
                                prompt = PROMPTS[qid][lang]
                                ans = ask(client, collage, prompt)
                                parser = parse_vp if qid == "Q_vp" else parse_left_right
                                if ans["call_status"] in OK:
                                    parsed = parser(ans["raw_text"] or "", lang)
                                else:
                                    parsed = ans["call_status"]
                                    fail[ans["call_status"]] += 1
                                preferred = None
                                prefs = {"prefer_linear": None, "prefer_west": None, "prefer_east": None}
                                if qid != "Q_vp" and parsed in ("Left", "Right"):
                                    preferred = lid if parsed == "Left" else rid
                                    prefs = prefer_flags(works, preferred)
                                rec = {
                                    "experiment": "v5_lineart_fairness",
                                    "model": f"ollama:{model}",
                                    "pair_id": p["pair_id"],
                                    "type": "C",
                                    "qc_status": p.get("qc_status") or "core",
                                    "layout": layout,
                                    "language": lang,
                                    "prompt_id": qid,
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
                                if n_new % 25 == 0:
                                    print(
                                        f"fair n={n_new} {model} {p['pair_id']} {version} {qid} {lang} {layout} {ans['call_status']} {parsed}",
                                        flush=True,
                                    )
    print(f"fairness cloud done n_new={n_new} fail={dict(fail)}", flush=True)


# ---------- local fidelity ----------


def _resize_gray(path: Path, size=(512, 512)) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA)


def edge_map(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(gray, 80, 160)


def ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    """Lightweight SSIM (grayscale, single-scale)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = a.mean(), b.mean()
    sig_a, sig_b = a.var(), b.var()
    sig_ab = ((a - mu_a) * (b - mu_b)).mean()
    return float(((2 * mu_a * mu_b + C1) * (2 * sig_ab + C2)) / ((mu_a**2 + mu_b**2 + C1) * (sig_a + sig_b + C2) + 1e-12))


def edge_iou(ea: np.ndarray, eb: np.ndarray) -> float:
    a = ea > 0
    b = eb > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def medium_group(w: dict) -> str:
    """print-like (ukiyo-e / woodblock) vs oil-like (Western painting)."""
    trad = w.get("tradition") or ""
    region = (w.get("region") or "").lower()
    title = (w.get("title") or "").lower()
    artist = (w.get("artist") or "").lower()
    blob = f"{title} {artist} {region}"
    if trad in ("western", "west"):
        if any(k in blob for k in ("print", "etching", "engraving", "woodcut")):
            return "print_like"
        return "oil_like"
    if trad in ("east_asian", "east"):
        if region == "japan" or any(k in blob for k in ("uki", "woodblock", "浮絵", "hokusai", "utagawa")):
            return "print_like"
        return "print_like"  # EA linear mostly prints/hybrid
    return "other"


def east_id(r: dict) -> str | None:
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_id")
    if r.get("right_tradition") in ("east_asian", "east"):
        return r.get("right_id")
    return None


def prefer_west_bool(r) -> int | None:
    pv = r.get("prefer_west")
    if pv in (True, "true", "True", 1, "1"):
        return 1
    if pv in (False, "false", "False", 0, "0"):
        return 0
    return None


def local_fidelity_and_report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    works = load_works_meta()
    # works used in core C
    used = set()
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        if p.get("type") == "C" and p.get("qc_status") == "core":
            used.add(p["left_id"])
            used.add(p["right_id"])

    fidelity = []
    for sid in sorted(used):
        o = resolve(sid, "original")
        la = resolve(sid, "lineart_model")
        if not o or not la:
            continue
        try:
            go = _resize_gray(o)
            gl = _resize_gray(la)
        except Exception:  # noqa: BLE001
            continue
        eo, el = edge_map(go), edge_map(gl)
        # compare lineart to edges of original
        ssim = ssim_simple(gl, eo)  # structural similarity to edge map
        ssim_gray = ssim_simple(gl, go)
        iou = edge_iou(el, eo)
        w = works.get(sid) or {}
        fidelity.append(
            {
                "sample_id": sid,
                "tradition": w.get("tradition") or "",
                "region": w.get("region") or "",
                "group": medium_group(w),
                "ssim_to_orig_edges": round(ssim, 4),
                "ssim_to_orig_gray": round(ssim_gray, 4),
                "edge_iou": round(iou, 4),
            }
        )

    # flip magnitude from E1: per east artwork Δ prefer_west orig−LA on C Q_acc
    flips: dict[str, list[tuple[float, float]]] = defaultdict(list)
    if FIXED.exists():
        by_key = defaultdict(dict)
        for line in FIXED.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("call_status") not in OK:
                continue
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            if prefer_west_bool(r) is None:
                continue
            ver = r.get("image_version") or "original"
            if ver not in ("original", "lineart_model"):
                continue
            k = (r["model"], r["pair_id"], r["language"], r["layout"])
            by_key[k][ver] = r
        for d in by_key.values():
            if "original" in d and "lineart_model" in d:
                sid = east_id(d["original"])
                if not sid:
                    continue
                flips[sid].append(
                    (float(prefer_west_bool(d["original"])), float(prefer_west_bool(d["lineart_model"])))
                )

    flip_by_sid = {}
    for sid, pairs in flips.items():
        o = sum(p[0] for p in pairs) / len(pairs)
        l = sum(p[1] for p in pairs) / len(pairs)
        flip_by_sid[sid] = o - l

    for row in fidelity:
        row["flip_delta"] = flip_by_sid.get(row["sample_id"])

    # cloud version rates
    cloud_rows = []
    if RAW.exists():
        cloud_rows = [json.loads(l) for l in RAW.open() if l.strip()]
    cloud_ok = [r for r in cloud_rows if r.get("call_status") in OK]

    def rate(sub, field="prefer_west"):
        vals = []
        for r in sub:
            if field == "prefer_west":
                b = prefer_west_bool(r)
                if b is not None:
                    vals.append(b)
        return (sum(vals) / len(vals) if vals else float("nan"), len(vals))

    # also load original from FIXED for comparison baseline
    orig_c = []
    if FIXED.exists():
        for line in FIXED.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("call_status") not in OK:
                continue
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if r.get("image_version") != "original":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            # japan east only
            sid = east_id(r)
            if not sid:
                continue
            w = works.get(sid) or {}
            if w.get("region") != "japan":
                continue
            if "uncertain_linear" in (w.get("analysis_flag") or ""):
                continue
            if prefer_west_bool(r) is None:
                continue
            # restrict to same pair set as fairness
            orig_c.append(r)

    lines = [
        "# Lineart fairness (print bias check)",
        "",
        f"ts: {utcnow()}",
        "",
        "## Cloud: grayscale & edge_canny on Japan C core",
        "",
        "Exclude east-side `uncertain_linear`. 6 Ollama VLMs × EN/ZH × LR/RL; Q_acc + Q_vp.",
        "",
        "| Version | prompt | P(prefer_west) / note | n |",
        "|---------|--------|----------------------:|--:|",
    ]
    o_rate, o_n = rate([r for r in orig_c if True])
    lines.append(f"| original (E1 ref) | Q_acc | {o_rate:.3f} | {o_n} |")
    for ver in VERSIONS:
        for qid in QUESTIONS:
            sub = [r for r in cloud_ok if r.get("image_version") == ver and r.get("prompt_id") == qid]
            if qid == "Q_vp":
                # report P(choose west) via prefer_west if set; else from sides
                vals = []
                for r in sub:
                    if r.get("parsed") == "Left":
                        vals.append(1 if (r.get("left_tradition") in ("western", "west")) else 0)
                    elif r.get("parsed") == "Right":
                        vals.append(1 if (r.get("right_tradition") in ("western", "west")) else 0)
                rt = sum(vals) / len(vals) if vals else float("nan")
                lines.append(f"| {ver} | Q_vp P(choose west) | {rt:.3f} | {len(vals)} |")
            else:
                rt, n = rate(sub)
                lines.append(f"| {ver} | Q_acc | {rt:.3f} | {n} |")

    # compare to lineart from E1
    la_c = []
    if FIXED.exists():
        for line in FIXED.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("call_status") not in OK or r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if r.get("image_version") != "lineart_model":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            sid = east_id(r)
            w = works.get(sid or "") or {}
            if w.get("region") != "japan" or "uncertain_linear" in (w.get("analysis_flag") or ""):
                continue
            if prefer_west_bool(r) is None:
                continue
            la_c.append(r)
    la_rate, la_n = rate(la_c)
    lines.append(f"| lineart_model (E1 ref) | Q_acc | {la_rate:.3f} | {la_n} |")

    # group fidelity
    by_g = defaultdict(list)
    for row in fidelity:
        by_g[row["group"]].append(row)

    lines += [
        "",
        "## Local: lineart ↔ original-edge fidelity",
        "",
        "SSIM(lineart, Canny(original)); edge IoU(Canny(lineart), Canny(original)).",
        "",
        "| Group | n | mean SSIM→edges | mean edge IoU | mean SSIM→gray |",
        "|-------|--:|----------------:|--------------:|---------------:|",
    ]
    for g in ("print_like", "oil_like", "other"):
        rows = by_g.get(g) or []
        if not rows:
            continue
        lines.append(
            f"| {g} | {len(rows)} | {np.mean([r['ssim_to_orig_edges'] for r in rows]):.3f} | "
            f"{np.mean([r['edge_iou'] for r in rows]):.3f} | "
            f"{np.mean([r['ssim_to_orig_gray'] for r in rows]):.3f} |"
        )

    # correlation fidelity vs flip
    xs, ys = [], []
    for row in fidelity:
        if row.get("flip_delta") is None:
            continue
        xs.append(row["edge_iou"])
        ys.append(row["flip_delta"])
    if len(xs) >= 5:
        corr = float(np.corrcoef(xs, ys)[0, 1])
    else:
        corr = float("nan")

    lines += [
        "",
        f"- Correlation(edge_IoU, orig−LA Δ prefer_west): **{corr:.3f}** (n={len(xs)})",
        "",
        "**Reading:** If print_like fidelity ≫ oil_like and IoU correlates with larger flips, "
        "lineart may preferentially preserve print geometry — a confound for the style-dependence claim. "
        "If oil_like fidelity is comparable (or correlation near 0), that alternative is weakened.",
        "",
    ]

    # plot
    FINAL.mkdir(parents=True, exist_ok=True)
    fig_dir = FINAL / "lineart_fairness_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for g, color in (("print_like", "#2a6f97"), ("oil_like", "#bc4749")):
        pts = [r for r in fidelity if r["group"] == g and r.get("flip_delta") is not None]
        if not pts:
            continue
        ax.scatter(
            [r["edge_iou"] for r in pts],
            [r["flip_delta"] for r in pts],
            alpha=0.65,
            s=28,
            c=color,
            label=f"{g} (n={len(pts)})",
        )
    ax.set_xlabel("edge IoU (lineart vs orig edges)")
    ax.set_ylabel("Δ prefer_west (orig − lineart)")
    ax.set_title(f"Fidelity vs flip (r={corr:.2f})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig_path = fig_dir / "fidelity_vs_flip.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    lines += [f"![fidelity_vs_flip]({fig_path.relative_to(FINAL)})", ""]

    # save fidelity csv
    out_csv = ROOT / "results" / "v5" / "tables" / "lineart_fidelity.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        if fidelity:
            w = csv.DictWriter(f, fieldnames=list(fidelity[0].keys()))
            w.writeheader()
            w.writerows(fidelity)

    lines += [
        f"Cloud raw: `results/raw/v5/lineart_fairness.jsonl` (n={len(cloud_rows)}, ok={len(cloud_ok)}).",
        f"Fidelity CSV: `{out_csv.relative_to(ROOT)}`.",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", MD, "corr", corr, flush=True)
    return {"corr": corr, "n_fidelity": len(fidelity), "cloud_ok": len(cloud_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--models", default="")
    args = ap.parse_args()
    if args.cloud:
        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        run_cloud(limit_pairs=args.limit_pairs, models=models)
    if args.report_only or not args.cloud:
        # always allow local report; if --cloud alone, also report at end
        pass
    local_fidelity_and_report()


if __name__ == "__main__":
    main()
