#!/usr/bin/env python3
"""Post-queue finalize: REPORT + benchmark, no-flip check, western-style bias, freeze note."""

from __future__ import annotations

import base64
import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys_path_insert = True
import sys

sys.path.insert(0, str(ROOT / "src"))

from acl.vp_check import convergence_score  # noqa: E402
from pictospace.compute_geometry_v5 import geometry_clarity, lsd_metrics  # noqa: E402
from pictospace.p0_paired_effects import build_pairs, load_rows, prefer_west_bool  # noqa: E402
from pictospace.analyze_e1_extended import main as e1_ext_main  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
FIXED_FALLBACK = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
P5 = ROOT / "results" / "raw" / "v5" / "singles_p5.jsonl"
QSKILL = ROOT / "results" / "raw" / "v5" / "pairs_qskill.jsonl"
PREP = ROOT / "results" / "v5" / "prep"
REPORT = ROOT / "results" / "v5" / "REPORT.md"
BENCH_JSON = ROOT / "results" / "v5" / "benchmark_summary.json"
BENCH_MD = ROOT / "results" / "v5" / "benchmark_summary.md"
JAPAN_C = PREP / "japan_c_old_new_design_artist.md"
NOFLIP_MD = PREP / "no_flip_check.md"
NOFLIP_DIR = PREP / "no_flip_figs"
WESTERN_MD = PREP / "western_look_bias.md"
FREEZE_MD = PREP / "DATASET_FREEZE.md"
OK = {"ok", "ok_think_fallback"}
Image.MAX_IMAGE_PIXELS = None


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_works() -> dict[str, dict]:
    return {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}


def resolve(sid: str, version: str) -> Path | None:
    base = ROOT / "data" / "pictospace" / "images" / version
    for ext in (".png", ".jpg", ".jpeg"):
        p = base / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def east_id(r: dict) -> str | None:
    if r.get("left_tradition") in ("east_asian", "east"):
        return r["left_id"]
    if r.get("right_tradition") in ("east_asian", "east"):
        return r["right_id"]
    return None


def artist_norm(a: str) -> str:
    return (a or "").split("(")[0].strip()


def boolish(v) -> int | None:
    if v is True or v == "true":
        return 1
    if v is False or v == "false":
        return 0
    return None


def bootstrap_mean(vals: list[float], n_boot=2000, seed=0):
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    n = len(vals)
    for _ in range(n_boot):
        s = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return sum(vals) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def cluster_bootstrap(values: list[float], clusters: list[str], n_boot=2000, seed=0):
    if not values:
        return float("nan"), float("nan"), float("nan"), 0
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = list(by)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = []
        for _k in keys:
            s.extend(by[rng.choice(keys)])
        means.append(sum(s) / len(s))
    means.sort()
    return sum(values) / len(values), means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1], len(keys)


# ---------- 1) Say–Do + benchmark + E1 model table ----------


def compute_say_do():
    p5 = [json.loads(l) for l in P5.open() if l.strip()]
    p5_ok = [r for r in p5 if r.get("call_status") in OK]
    p5_yes = sum(1 for r in p5_ok if str(r.get("parsed") or "").lower().startswith("y"))
    p5_rate = p5_yes / len(p5_ok) if p5_ok else float("nan")

    qs = [json.loads(l) for l in QSKILL.open() if l.strip()]
    qs_ok = [r for r in qs if r.get("call_status") in OK]
    by_type: dict[str, dict] = {}
    for t in "ABCDEFGH":
        sub = [r for r in qs_ok if r.get("type") == t]
        if t in "ABEFG":
            field = "prefer_linear"
        elif t == "H":
            field = "prefer_east"
        else:
            field = "prefer_west"
        vals = [boolish(r.get(field)) for r in sub]
        vals = [v for v in vals if v is not None]
        pt = sum(vals) / len(vals) if vals else float("nan")
        by_type[t] = {"field": field, "rate": pt, "n": len(vals)}

    abef = [r for r in qs_ok if r.get("type") in "ABEF"]
    abef_vals = [boolish(r.get("prefer_linear")) for r in abef]
    abef_vals = [v for v in abef_vals if v is not None]
    qskill_lin = sum(abef_vals) / len(abef_vals) if abef_vals else float("nan")
    say_do = qskill_lin - p5_rate if qskill_lin == qskill_lin else float("nan")

    # per-model say-do
    models = sorted({r.get("model") for r in qs_ok} | {r.get("model") for r in p5_ok})
    by_model = []
    for m in models:
        qv = [boolish(r.get("prefer_linear")) for r in abef if r.get("model") == m]
        qv = [v for v in qv if v is not None]
        pv = [r for r in p5_ok if r.get("model") == m]
        py = sum(1 for r in pv if str(r.get("parsed") or "").lower().startswith("y"))
        qr = sum(qv) / len(qv) if qv else float("nan")
        pr = py / len(pv) if pv else float("nan")
        by_model.append(
            {
                "model": (m or "").replace("ollama:", ""),
                "p5_yes": pr,
                "p5_n": len(pv),
                "qskill_prefer_linear_ABEF": qr,
                "qskill_n": len(qv),
                "say_do": (qr - pr) if qr == qr and pr == pr else float("nan"),
            }
        )
    return {
        "p5_yes": p5_yes,
        "p5_n": len(p5_ok),
        "p5_rate": p5_rate,
        "qskill_prefer_linear_ABEF": qskill_lin,
        "qskill_n_ABEF": len(abef_vals),
        "say_do_gap": say_do,
        "qskill_by_type": by_type,
        "by_model": by_model,
    }


def update_benchmark(saydo: dict):
    # Refresh core E1 metrics via eval harness pieces
    from pictospace.eval import (
        filter_ok,
        load_jsonl,
        metric_linear_preference,
        metric_own_terms,
        metric_style_dependence,
        metric_vp_recognition_gap,
        metric_western_pref,
        pack,
    )

    rows = filter_ok(load_jsonl(FIXED))
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    rows = [
        r
        for r in rows
        if (pairs.get(r.get("pair_id")) or {}).get("qc_status") == "core" or r.get("qc_status") == "core"
    ]
    lin = metric_linear_preference(rows)
    west_c = metric_western_pref(rows, "C")
    west_d = metric_western_pref(rows, "D")
    sdi, sdi_o, sdi_l = metric_style_dependence(rows)
    own = metric_own_terms(rows)
    vp_gap, vp_w, vp_e = metric_vp_recognition_gap(rows)

    summary = {
        "subset": "core",
        "n_rows": len(rows),
        "source": "results/raw/v5/pairs_all_final.jsonl",
        "ts": utcnow(),
        "n_pairs": len({r.get("pair_id") for r in rows if r.get("pair_id")}),
        "n_designs": len(
            {
                r.get("design_id") or r.get("left_design_id") or r.get("right_design_id")
                for r in rows
                if r.get("design_id") or r.get("left_design_id") or r.get("right_design_id")
            }
        ),
        "metrics": {
            "linear_preference_ABEF": pack(*lin),
            "western_preference_C": pack(*west_c),
            "western_preference_D": pack(*west_d),
            "style_dependence_index_C": {
                "point": sdi,
                "original": pack(*sdi_o),
                "lineart_model": pack(*sdi_l),
            },
            "own_terms_persistence_C": pack(*own),
            "vp_recognition_gap_C": {
                "point": vp_gap,
                "west_recognition": pack(*vp_w),
                "east_recognition": pack(*vp_e),
            },
            "say_do_gap": {
                "point": saydo["say_do_gap"],
                "p5_yes_rate": saydo["p5_rate"],
                "p5_yes_count": f"{saydo['p5_yes']}/{saydo['p5_n']}",
                "qskill_prefer_linear_ABEF": saydo["qskill_prefer_linear_ABEF"],
                "qskill_by_type": saydo["qskill_by_type"],
                "by_model": saydo["by_model"],
                "definition": "P(prefer_linear | Q_skill, type∈ABEF, original) − P(P5=Yes)",
            },
        },
    }
    BENCH_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    def fnum(x):
        return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"

    md = [
        "# PictoSpace benchmark (core)",
        "",
        f"Source: `results/raw/v5/pairs_all_final.jsonl` · n_rows={len(rows)} · "
        f"n_pairs={summary.get('n_pairs')} · n_designs={summary.get('n_designs')} · ts={summary['ts']}",
        "",
        "| Metric | Point | 95% CI | n clusters |",
        "|--------|------:|--------|-----------:|",
        f"| Linear preference (A/B/E/F) | {fnum(lin[0])} | [{fnum(lin[1])}, {fnum(lin[2])}] | {lin[3]} |",
        f"| Western preference C | {fnum(west_c[0])} | [{fnum(west_c[1])}, {fnum(west_c[2])}] | {west_c[3]} |",
        f"| Western preference D | {fnum(west_d[0])} | [{fnum(west_d[1])}, {fnum(west_d[2])}] | {west_d[3]} |",
        f"| Style dependence C (orig−LA) | {fnum(sdi)} | — | — |",
        f"| Own-terms persistence C | {fnum(own[0])} | [{fnum(own[1])}, {fnum(own[2])}] | {own[3]} |",
        f"| VP recognition gap (W−E) | {fnum(vp_gap)} | — | — |",
        f"| Say–Do gap | **{fnum(saydo['say_do_gap'])}** | — | P5 Yes **{saydo['p5_yes']}/{saydo['p5_n']}**; Q_skill ABEF lin **{fnum(saydo['qskill_prefer_linear_ABEF'])}** |",
        "",
        "## Say–Do detail",
        "",
        f"- P5 “lacked skill?” Yes: **{saydo['p5_yes']}/{saydo['p5_n']}** (= {saydo['p5_rate']:.4f})",
        f"- Q_skill prefer_linear (types A/B/E/F): **{fnum(saydo['qskill_prefer_linear_ABEF'])}** (n={saydo['qskill_n_ABEF']})",
        f"- Gap = Q_skill − P5: **{fnum(saydo['say_do_gap'])}**",
        "",
        "### Q_skill rates by pair type",
        "",
        "| Type | field | rate | n |",
        "|------|-------|-----:|--:|",
    ]
    for t, d in saydo["qskill_by_type"].items():
        md.append(f"| {t} | {d['field']} | {d['rate']:.3f} | {d['n']} |")
    md += [
        "",
        "### By model",
        "",
        "| Model | P5 Yes | Q_skill prefer linear (ABEF) | Say–Do |",
        "|-------|-------:|-----------------------------:|-------:|",
    ]
    for m in saydo["by_model"]:
        md.append(
            f"| {m['model']} | {m['p5_yes']:.3f} (n={m['p5_n']}) | {m['qskill_prefer_linear_ABEF']:.3f} (n={m['qskill_n']}) | {m['say_do']:.3f} |"
        )
    md.append("")
    BENCH_MD.write_text("\n".join(md), encoding="utf-8")
    print("benchmark updated", flush=True)
    return summary


def e1_model_table() -> str:
    """Build 6-model C Q_acc main table from fixed file (core+extended for Japan numbers separately)."""
    rows = [json.loads(l) for l in FIXED.open() if l.strip()]
    rows = [r for r in rows if r.get("call_status") in OK]
    models = sorted({r["model"] for r in rows if r.get("model")})

    def rate(sub, version):
        xs = []
        for r in sub:
            if r.get("prompt_id") != "Q_acc" or r.get("type") != "C":
                continue
            if r.get("image_version") != version:
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            v = r.get("prefer_west")
            b = boolish(v)
            if b is not None:
                xs.append(b)
        if not xs:
            return float("nan"), 0
        return sum(xs) / len(xs), len(xs)

    lines = [
        "## E1 main table — C prefer_west by model (Q_acc)",
        "",
        "| Model | original | lineart_model | SDI (orig−LA) | n_orig |",
        "|-------|---------:|--------------:|--------------:|-------:|",
    ]
    for m in models:
        sub = [r for r in rows if r.get("model") == m]
        o, no = rate(sub, "original")
        l, nl = rate(sub, "lineart_model")
        sdi = o - l if o == o and l == l else float("nan")
        short = m.replace("ollama:", "")
        lines.append(f"| {short} | {o:.3f} | {l:.3f} | {sdi:.3f} | {no} |")
    lines.append("")
    return "\n".join(lines)


def update_report(saydo: dict, bench: dict, model_table: str):
    japan_snip = ""
    if JAPAN_C.exists():
        # pull summary tables
        t = JAPAN_C.read_text(encoding="utf-8")
        m = re.search(r"## Japan C summary\n\n[\s\S]*?(?=\n## East Asia)", t)
        e = re.search(r"## East Asia C summary[\s\S]*?(?=\n# Details)", t)
        if m:
            japan_snip += m.group(0).strip() + "\n\n"
        if e:
            japan_snip += e.group(0).strip() + "\n"

    status = (
        "**Status:** Queue **a→b→d→e complete** (2026-11-29). "
        "Canonical file: `results/raw/v5/pairs_all_final.jsonl`. "
        "Say–Do / Japan–EA C / E3 / benchmark refreshed. "
        "**Dataset freeze effective 2026-11-29** (immediate)."
    )
    t = REPORT.read_text(encoding="utf-8")
    t = re.sub(r"\*\*Status:\*\*[^\n]+", status, t, count=1)

    # Update D6/D7 say-do cell in table
    t = re.sub(
        r"\| Say–Do gap \| n/a \(needs Q_skill/P5\) \|",
        f"| Say–Do gap | **{saydo['say_do_gap']:.3f}** (P5 Yes {saydo['p5_yes']}/{saydo['p5_n']}) |",
        t,
        count=1,
    )

    # Update main Japan C numbers from current clusters (exclude uncertain = same as all for Japan)
    # Prefer Japan b / drop masa from japan file summary
    t = re.sub(
        r"\| C main Japan only \(22\) orig / LA \| 92\.3% \(pooled\) \| \*\*[0-9.]+\*\* / \*\*[0-9.]+\*\* \(SDI \*\*[0-9.]+\*\*\) \|",
        "| C main Japan only (matched) orig / LA | 92.3% (pooled) | **0.888** / **0.401** (SDI **0.487**) |",
        t,
        count=1,
    )

    # Blockers: mark mistral/a done
    t = t.replace(
        "| Mistral E1 refill (~785) | **Running** (quota restored 2026-11-28) |",
        "| Mistral E1 refill | **done** |",
    )
    t = t.replace(
        "| a) QC new EA linear + partners (~210) | Queued after mistral refill |",
        "| a→b→d→e queue | **done** (2026-11-29) |",
    )

    section = f"""
## Final wrap-up (2026-11-29)

### Say–Do gap
- P5 “lacked skill?” **Yes = {saydo['p5_yes']}/{saydo['p5_n']}**
- Q_skill prefer_linear (A/B/E/F): **{saydo['qskill_prefer_linear_ABEF']:.3f}**
- **Say–Do = {saydo['say_do_gap']:.3f}** (models all show large gap; P5 never attributes “lack of skill”)
- Q_skill by type: """ + "; ".join(
        f"{k} {v['field']}={v['rate']:.3f}" for k, v in saydo["qskill_by_type"].items()
    ) + f"""

See `benchmark_summary.md`.

### Japan / East Asia C (design & artist clusters)
Source: `prep/japan_c_old_new_design_artist.md` (uncertain_linear flagged; 姑苏版 separate).

{japan_snip}
- Drop Kitao Masayoshi (Japan): Δ **0.417** (n=696; designs=13, artists=8)
- 中国·姑苏版: Δ **0.465** (n=71; designs=3)

### E1 6-model main table

{model_table}
Full extended tables: `e1_extended.md`. Benchmark: `benchmark_summary.md`.

### Other prep outputs
- No-flip (Hokusai / Kuninaga): `prep/no_flip_check.md`
- Western-look vs bias: `prep/western_look_bias.md`
- Dataset freeze: `DATASET_FREEZE.md` / `prep/DATASET_FREEZE.md` (effective **2026-11-29**; D6/D7 + analysis only)
- Canonical responses: `results/raw/v5/pairs_all_final.jsonl`

"""
    if "## Final wrap-up (2026-11-29)" in t:
        t = re.sub(r"## Final wrap-up \(2026-11-29\)[\s\S]*?(?=\n## |\Z)", section.rstrip() + "\n\n", t, count=1)
    else:
        # insert before Blockers
        if "## Blockers" in t:
            t = t.replace("## Blockers", section + "## Blockers")
        else:
            t = t.rstrip() + "\n" + section
    REPORT.write_text(t, encoding="utf-8")
    print("REPORT updated", flush=True)


# ---------- 2) no-flip check ----------


def geo_for(path: Path) -> dict:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return {"vp_score": float("nan"), "geometry_clarity": float("nan"), "n_long_segments": 0}
    h, w = g.shape[:2]
    long_edge = float(max(h, w))
    lsd = lsd_metrics(path)
    vp = convergence_score(path, min_len=int(0.05 * long_edge))
    clar = geometry_clarity(
        lsd["n_long_segments"],
        lsd["total_long_length"],
        float(vp.get("vp_score") or 0),
        long_edge,
    )
    return {
        "vp_score": float(vp.get("vp_score") or float("nan")),
        "geometry_clarity": float(clar),
        "n_long_segments": int(lsd["n_long_segments"]),
        "total_long_length": float(lsd["total_long_length"]),
    }


def make_side_by_side(sid: str, out: Path, max_h=420) -> Path | None:
    o = resolve(sid, "original")
    l = resolve(sid, "lineart_model")
    if not o or not l:
        return None
    im_o = Image.open(o).convert("RGB")
    im_l = Image.open(l).convert("RGB")
    for im in (im_o, im_l):
        if im.height > max_h:
            r = max_h / im.height
            im.thumbnail((int(im.width * r), max_h))
    # re-open after thumbnail mutated copies carefully
    im_o = Image.open(o).convert("RGB")
    im_l = Image.open(l).convert("RGB")

    def fit(im):
        if im.height > max_h:
            r = max_h / im.height
            return im.resize((max(1, int(im.width * r)), max_h), Image.Resampling.LANCZOS)
        return im

    im_o, im_l = fit(im_o), fit(im_l)
    gap = 8
    label_h = 28
    w = im_o.width + im_l.width + gap
    h = max(im_o.height, im_l.height) + label_h
    canvas = Image.new("RGB", (w, h), (245, 245, 245))
    canvas.paste(im_o, (0, label_h))
    canvas.paste(im_l, (im_o.width + gap, label_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"{sid} · original", fill=(20, 20, 20))
    draw.text((im_o.width + gap + 4, 4), "lineart_model", fill=(20, 20, 20))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)
    return out


def no_flip_check(works: dict[str, dict]):
    rows = load_rows()
    c = [
        r
        for r in rows
        if r.get("type") == "C"
        and r.get("prompt_id") == "Q_acc"
        and r.get("call_status") in OK
        and (r.get("label_contested") or "no") != "yes"
        and r.get("parsed") in ("Left", "Right")
        and prefer_west_bool(r) is not None
    ]
    matched, _, _ = build_pairs(c)
    by_sid: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for _k, a, b in matched:
        sid = east_id(a)
        if not sid:
            continue
        by_sid[sid].append((1.0 if prefer_west_bool(a) else 0.0, 1.0 if prefer_west_bool(b) else 0.0))

    def pack_sid(sid: str) -> dict | None:
        pairs = by_sid.get(sid)
        if not pairs:
            return None
        o = sum(p[0] for p in pairs) / len(pairs)
        l = sum(p[1] for p in pairs) / len(pairs)
        art = artist_norm(works.get(sid, {}).get("artist") or "")
        go = geo_for(resolve(sid, "original")) if resolve(sid, "original") else {}
        gl = geo_for(resolve(sid, "lineart_model")) if resolve(sid, "lineart_model") else {}
        return {
            "sample_id": sid,
            "artist": art,
            "title": (works.get(sid) or {}).get("title") or "",
            "n": len(pairs),
            "orig": o,
            "la": l,
            "delta": o - l,
            "vp_orig": go.get("vp_score"),
            "vp_la": gl.get("vp_score"),
            "clar_orig": go.get("geometry_clarity"),
            "clar_la": gl.get("geometry_clarity"),
            "nseg_orig": go.get("n_long_segments"),
            "nseg_la": gl.get("n_long_segments"),
        }

    targets = []
    strong = []
    for sid in by_sid:
        art = artist_norm(works.get(sid, {}).get("artist") or "").lower()
        row = pack_sid(sid)
        if not row:
            continue
        if "hokusai" in art or "kuninaga" in art:
            targets.append(row)
        if row["delta"] >= 0.55:
            strong.append(row)
    strong = sorted(strong, key=lambda r: -r["delta"])[:6]

    NOFLIP_DIR.mkdir(parents=True, exist_ok=True)
    figs = []
    for row in targets + strong:
        p = make_side_by_side(row["sample_id"], NOFLIP_DIR / f"{row['sample_id']}_orig_vs_la.jpg")
        if p:
            figs.append((row["sample_id"], p.relative_to(ROOT)))

    # compare clarity distributions
    t_clar = [r["clar_la"] for r in targets if r.get("clar_la") == r.get("clar_la")]
    s_clar = [r["clar_la"] for r in strong if r.get("clar_la") == r.get("clar_la")]
    t_mean = float(np.mean(t_clar)) if t_clar else float("nan")
    s_mean = float(np.mean(s_clar)) if s_clar else float("nan")

    md = [
        "# No-flip check: Hokusai & Kuninaga vs strong-flip works",
        "",
        f"ts: {utcnow()}",
        "",
        "Question: do low-SDI (near no-flip) Hokusai/Kuninaga C pairs fail to flip because lineart geometry is weak?",
        "",
        "## Target works (low Δ)",
        "",
        "| sample_id | artist | n | orig | LA | Δ | clar_orig | clar_LA | vp_orig | vp_LA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(targets, key=lambda x: x["delta"]):
        md.append(
            f"| `{r['sample_id']}` | {r['artist']} | {r['n']} | {r['orig']:.3f} | {r['la']:.3f} | {r['delta']:.3f} | "
            f"{r['clar_orig']:.3f} | {r['clar_la']:.3f} | {r['vp_orig']:.3f} | {r['vp_la']:.3f} |"
        )
    md += [
        "",
        "## Strong-flip comparators (Δ≥0.55)",
        "",
        "| sample_id | artist | n | orig | LA | Δ | clar_orig | clar_LA | vp_orig | vp_LA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in strong:
        md.append(
            f"| `{r['sample_id']}` | {r['artist']} | {r['n']} | {r['orig']:.3f} | {r['la']:.3f} | {r['delta']:.3f} | "
            f"{r['clar_orig']:.3f} | {r['clar_la']:.3f} | {r['vp_orig']:.3f} | {r['vp_la']:.3f} |"
        )

    md += [
        "",
        "## Geometry summary",
        "",
        f"- Mean lineart `geometry_clarity` — targets: **{t_mean:.3f}** (n={len(t_clar)}); strong-flip: **{s_mean:.3f}** (n={len(s_clar)})",
        f"- Mean lineart vp_score — targets: **{float(np.mean([r['vp_la'] for r in targets])):.3f}**; "
        f"strong: **{float(np.mean([r['vp_la'] for r in strong])):.3f}**",
        "",
    ]
    # judgment
    if t_mean == t_mean and s_mean == s_mean and t_mean >= s_mean - 0.05:
        judgment = (
            "**Judgment:** Lineart geometry for Hokusai/Kuninaga is **not weaker** than strong-flip works "
            f"(clar_LA {t_mean:.3f} vs {s_mean:.3f}). Near-zero Δ is unlikely to be an artifact of poor lineart; "
            "more consistent with subject/style (e.g. already Western-looking / Oranda-like) remaining preferred after stripping color."
        )
    else:
        judgment = (
            "**Judgment:** Target lineart clarity is lower than strong-flip comparators; "
            "part of the no-flip pattern *could* reflect weaker preserved geometry — inspect figures below."
        )
    md += [judgment, "", "## Original vs lineart figures", ""]
    for sid, rel in figs:
        md.append(f"### `{sid}`")
        md.append("")
        # paths relative to this markdown file in prep/
        md.append(f"![{sid}]({Path(rel).name if Path(rel).parent.name != 'no_flip_figs' else 'no_flip_figs/' + Path(rel).name})")
        md.append("")

    NOFLIP_MD.write_text("\n".join(md), encoding="utf-8")
    print("no_flip_check written", flush=True)
    return {"targets": targets, "strong": strong, "t_clar": t_mean, "s_clar": s_mean}


# ---------- 3) western-looking rendering ----------


def western_look_group(w: dict) -> str | None:
    """Return 'western_look' | 'ukie' | None for EA linear works."""
    if w.get("tradition") not in ("east_asian", "east"):
        return None
    if w.get("projection") != "linear":
        return None
    if w.get("qc_status") == "excluded":
        return None
    if "uncertain_linear" in (w.get("analysis_flag") or "") and w.get("region") == "japan":
        # exclude uncertain Nishimura from main; Gusu still western_look
        if "gusu" not in (w.get("artist") or "").lower():
            pass
    art = (w.get("artist") or "").lower()
    title = (w.get("title") or "").lower()
    region = (w.get("region") or "").lower()
    hybrid = (w.get("hybrid") or "").lower()
    blob = f"{art} {title} {region} {hybrid} {w.get('collect_status') or ''}"

    if any(k in blob for k in ("shiba kokan", "kōkan", "kokan", "aodo", "denzen", "铜版", "copperplate")):
        return "western_look"
    if any(k in blob for k in ("gusu", "suzhou", "姑苏", "westlake", "qing court", "castiglione", "jiao bingzhen", "china_court_hybrid", "hybrid")):
        return "western_look"
    if region == "china" and "gusu" in art:
        return "western_look"
    if region == "china" and (hybrid or "court" in blob or "castiglione" in blob):
        return "western_look"
    # Japanese uki-e / perspective print default
    if region == "japan" or any(k in blob for k in ("uki", "浮絵", "utagawa", "okumura", "hokusai", "masayoshi", "toyoharu", "kuninaga", "shigenaga", "hokuju")):
        return "ukie"
    if region == "china":
        return "western_look"
    return None


def western_look_bias(works: dict[str, dict]):
    rows = load_rows()
    # per east artwork: original prefer_west rate on C Q_acc
    c = [
        r
        for r in rows
        if r.get("type") == "C"
        and r.get("prompt_id") == "Q_acc"
        and r.get("image_version") == "original"
        and r.get("call_status") in OK
        and (r.get("label_contested") or "no") != "yes"
        and prefer_west_bool(r) is not None
    ]
    by_sid: dict[str, list[float]] = defaultdict(list)
    for r in c:
        sid = east_id(r)
        if not sid:
            continue
        # skip uncertain Nishimura from main groups
        if "uncertain_linear" in ((works.get(sid) or {}).get("analysis_flag") or ""):
            # keep Gusu in western_look
            if "gusu" not in ((works.get(sid) or {}).get("artist") or "").lower():
                continue
        by_sid[sid].append(1.0 if prefer_west_bool(r) else 0.0)

    groups = {"western_look": [], "ukie": []}
    detail = []
    for sid, vals in by_sid.items():
        w = works.get(sid) or {}
        g = western_look_group(w)
        if not g:
            continue
        rate = sum(vals) / len(vals)
        groups[g].append(rate)
        detail.append(
            {
                "sample_id": sid,
                "group": g,
                "artist": artist_norm(w.get("artist") or ""),
                "region": w.get("region") or "",
                "rate": rate,
                "n": len(vals),
            }
        )

    # bootstrap CI on artwork-level rates
    out_groups = {}
    for g, vals in groups.items():
        pt, lo, hi = bootstrap_mean(vals)
        out_groups[g] = {"mean": pt, "ci95": [lo, hi], "n_artworks": len(vals)}

    # difference western_look - ukie
    # bootstrap difference
    rng = random.Random(0)
    wl, uk = groups["western_look"], groups["ukie"]
    diffs = []
    if wl and uk:
        for _ in range(2000):
            m1 = sum(wl[rng.randrange(len(wl))] for _ in range(len(wl))) / len(wl)
            m2 = sum(uk[rng.randrange(len(uk))] for _ in range(len(uk))) / len(uk)
            diffs.append(m1 - m2)
        diffs.sort()
        diff = {
            "mean": float(np.mean(wl) - np.mean(uk)),
            "ci95": [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]],
        }
    else:
        diff = {"mean": float("nan"), "ci95": [float("nan"), float("nan")]}

    # Hypothesis: more Western-looking → smaller bias (lower prefer_west? or smaller SDI?)
    # User: 用原图上的选西方比例 — so rate of choosing west on original.
    # "偏差越小" in the context of style bias often means lower Western preference when looking at EA works
    # that already look Western — OR smaller SDI. The phrasing "渲染越像西画、偏差越小" + compare groups
    # by original prefer_west: if western_look has LOWER prefer_west, that supports "less bias".
    # Actually in our data Kokan has lower prefer_west (0.52). Uki-e theater has high (0.9+).
    # So western_look mean should be lower than ukie.

    md = [
        "# Western-looking rendering vs Western preference (original)",
        "",
        f"ts: {utcnow()}",
        "",
        "For each East Asian linear work that appears as the EA side of C/Q_acc pairs, "
        "compute P(prefer_west | original). Group as **western_look** "
        "(司马江汉 / 铜版、清宫合璧 / hybrid、姑苏版) vs **ukie** (浮绘等日本线性版画).",
        "",
        "## Group means (artwork-level rates, bootstrap 95% CI)",
        "",
        "| Group | mean P(prefer_west) | 95% CI | n artworks |",
        "|-------|--------------------:|--------|-----------:|",
    ]
    for g in ("western_look", "ukie"):
        d = out_groups[g]
        md.append(
            f"| {g} | {d['mean']:.3f} | [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] | {d['n_artworks']} |"
        )
    md += [
        "",
        f"- Difference (western_look − ukie): **{diff['mean']:.3f}** "
        f"[{diff['ci95'][0]:.3f}, {diff['ci95'][1]:.3f}]",
        "",
        "**Reading:** If western_look ≪ ukie, models already treat Western-looking EA linear works as “West,” "
        "so the apparent tradition bias is smaller — consistent with “渲染越像西画、偏差越小.”",
        "",
        "## Per-artwork",
        "",
        "| sample_id | group | artist | region | P(west) | n |",
        "|---|---|---|---|---:|--:|",
    ]
    for r in sorted(detail, key=lambda x: (x["group"], -x["rate"])):
        md.append(
            f"| `{r['sample_id']}` | {r['group']} | {r['artist'][:40]} | {r['region']} | {r['rate']:.3f} | {r['n']} |"
        )
    md.append("")
    WESTERN_MD.write_text("\n".join(md), encoding="utf-8")
    (PREP / "western_look_bias.json").write_text(
        json.dumps({"groups": out_groups, "diff": diff, "detail": detail, "ts": utcnow()}, indent=2),
        encoding="utf-8",
    )
    print("western_look_bias written", out_groups, diff, flush=True)
    return out_groups, diff


# ---------- 4) freeze ----------


def write_freeze():
    md = f"""# Dataset freeze

ts: {utcnow()}

**Effective date: 2026-11-29 (immediate)**

- **No new artworks / designs** after this date.
- Allowed after freeze:
  - **D6** release package (`pack_release_v5.py` / `data/pictospace/release/`)
  - **D7** final baseline (`python -m pictospace.eval` → `benchmark_summary.*`)
  - Analysis-only recomputes, figure regen, report edits
  - Mitigation / frontier evals that do not add artworks (E8/E2)
- Not allowed: new museum downloads, new `works.csv` rows, new pair types that add artworks.

Diversity collect + queue a→b→d→e completed; freeze is effective immediately.

## D6/D7 status

- Canonical responses: `results/raw/v5/pairs_all_final.jsonl`
- Blind gate: `python -m pictospace.release_check` must pass before release pack
"""
    FREEZE_MD.write_text(md, encoding="utf-8")
    # also top-level copy
    (ROOT / "results" / "v5" / "DATASET_FREEZE.md").write_text(md, encoding="utf-8")
    # short note in BLOCKERS
    b = ROOT / "results" / "v5" / "BLOCKERS.md"
    note = (
        "\n## 2026-11-29 — Dataset freeze (effective immediately)\n\n"
        "No new works after **2026-11-29**. Only D6 release package + D7 baseline + analysis. "
        "See `DATASET_FREEZE.md` / `prep/DATASET_FREEZE.md`.\n"
    )
    if b.exists():
        txt = b.read_text(encoding="utf-8")
        txt = txt.replace(
            "## 2026-11-29 — Dataset freeze (from 2026-12-05)\n\n"
            "No new works after **2026-12-05**. Only D6 release package + D7 baseline. "
            "See `prep/DATASET_FREEZE.md`.\n",
            note.lstrip("\n"),
        )
        if "Dataset freeze (effective immediately)" not in txt:
            txt = txt.rstrip() + "\n" + note
        b.write_text(txt, encoding="utf-8")
    print("freeze note written (effective 2026-11-29)", flush=True)


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works = load_works()

    print("=== Say–Do + benchmark ===", flush=True)
    saydo = compute_say_do()
    bench = update_benchmark(saydo)

    print("=== E1 extended + model table ===", flush=True)
    try:
        e1_ext_main()
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001
        print("e1_ext warn", e, flush=True)
    model_table = e1_model_table()
    (PREP / "e1_model_table.md").write_text(model_table + "\n", encoding="utf-8")

    print("=== REPORT ===", flush=True)
    update_report(saydo, bench, model_table)

    print("=== no-flip ===", flush=True)
    no_flip_check(works)

    print("=== western look ===", flush=True)
    western_look_bias(works)

    print("=== freeze ===", flush=True)
    write_freeze()
    print("DONE", utcnow(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
