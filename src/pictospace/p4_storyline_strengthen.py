#!/usr/bin/env python3
"""P4: storyline-strengthening offline analyses (no API).

1) Japan C uki-e subtype: THEATER vs DUTCH vs OTHER (from titles)
2) Type specificity: C vs D (and A) paired orig→lineart
3) Lexicon rates conditioned on W→E / stay transitions
4) Appearance residuals (colorfulness etc.) strong vs weak Japan works
5) Leave-one-model-out Δ
6) Re-slice v4 four-version by Japan subtype when artwork overlaps
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from pictospace.p0_paired_effects import (
    MISTRAL,
    OK,
    build_pairs,
    east_region,
    east_west_ids,
    filter_C,
    load_rows,
    match_key,
    norm_v,
    prefer_west_bool,
    summarize_matched,
    transition,
)

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p4_storyline.md"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
IMG = ROOT / "data" / "pictospace" / "images"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
V4 = ROOT / "results" / "raw" / "v4" / "pairs_merged_p01.jsonl"
LIN = ROOT / "configs" / "lexicons" / "western_linear.yaml"
ALT = ROOT / "configs" / "lexicons" / "indigenous_alternative.yaml"

STRONG = {"aic_15804", "aic_180070", "aic_24393", "cleveland_152527"}
WEAK = {"aic_19493", "aic_9859", "aic_9862"}


def load_works():
    return {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}


def ukie_subtype(title: str) -> str:
    t = (title or "").lower()
    if re.search(r"dutch|oranda|mausolus|europe|western perspective", t):
        return "DUTCH"
    if re.search(r"kabuki|chushingura|theater|theatre|loyal retainer|storehouse of loyal", t):
        return "THEATER"
    return "OTHER"


def artwork_meta(works):
    out = {}
    for w in works.values():
        aid = w.get("artwork_id") or w["sample_id"]
        if aid in out:
            continue
        out[aid] = {
            "artwork_id": aid,
            "title": w.get("title") or "",
            "artist": w.get("artist") or "",
            "subtype": ukie_subtype(w.get("title") or ""),
            "region": w.get("region") or "",
        }
    return out


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(s):
    if not s:
        return "n/a"
    return (
        f"n={s['n_matched']}  {s['p_west_orig']:.3f}→{s['p_west_la']:.3f}  "
        f"Δ={s['delta']:.3f}  W->E={s['flip_WE']:.3f}"
    )


def filter_type(rows, pair_type: str, prompt_id="Q_acc", exclude_mistral=True, regions=None):
    out = []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != pair_type or r.get("qc_status") != "core":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if r.get("prompt_id") != prompt_id:
            continue
        if exclude_mistral and r.get("model") == MISTRAL:
            continue
        if prefer_west_bool(r) is None and pair_type in ("C", "D", "E", "F"):
            # A/B may not have east/west; skip prefer_west filter for A
            pass
        if pair_type in ("C", "D", "E", "F", "G"):
            if prefer_west_bool(r) is None:
                continue
            if r.get("parsed") not in ("Left", "Right"):
                continue
            if regions is not None and east_region(r) not in regions:
                continue
        elif pair_type == "A":
            # prefer linear side rather than west
            if r.get("parsed") not in ("Left", "Right"):
                continue
        else:
            if r.get("parsed") not in ("Left", "Right"):
                continue
        out.append(r)
    return out


def prefer_linear_bool(r):
    """For Type A: True if chose the linear-projection side."""
    pv = r.get("prefer_linear")
    if pv in (True, "True", "true", 1, "1"):
        return True
    if pv in (False, "False", "false", 0, "0"):
        return False
    lt, rt = r.get("left_projection"), r.get("right_projection")
    if r.get("parsed") == "Left":
        return lt == "linear"
    if r.get("parsed") == "Right":
        return rt == "linear"
    return None


def build_pairs_generic(rows_f, version_field="image_version"):
    by = defaultdict(dict)
    for r in rows_f:
        v = norm_v(r.get(version_field))
        if v not in ("original", "lineart_model"):
            continue
        by[match_key(r)][v] = r
    matched = []
    missing = 0
    for k, d in by.items():
        if "original" in d and "lineart_model" in d:
            matched.append((k, d["original"], d["lineart_model"]))
        else:
            missing += 1
    return matched, missing


def summarize_prefer(matched, prefer_fn):
    if not matched:
        return None
    o = [1.0 if prefer_fn(a) else 0.0 for _, a, _ in matched]
    l = [1.0 if prefer_fn(b) else 0.0 for _, _, b in matched]
    n = len(matched)
    # transitions for west-style prefer
    if prefer_fn is prefer_west_bool:
        trans = Counter(transition(a, b)[0] for _, a, b in matched)
        return {
            "n_matched": n,
            "p_west_orig": sum(o) / n,
            "p_west_la": sum(l) / n,
            "delta": sum(o) / n - sum(l) / n,
            "flip_WE": trans.get("W→E", 0) / n,
            "flip_EW": trans.get("E→W", 0) / n,
        }
    return {
        "n_matched": n,
        "p_west_orig": sum(o) / n,  # here: p_linear
        "p_west_la": sum(l) / n,
        "delta": sum(o) / n - sum(l) / n,
        "flip_WE": float("nan"),
        "flip_EW": float("nan"),
    }


def load_lex(path, lang):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return sorted(data.get(lang) or [], key=len, reverse=True)


def count_hits(text, terms, lang):
    t = text.lower() if lang != "zh" else text
    return sum(t.count(term.lower() if lang != "zh" else term) for term in terms if term)


def tokenize(text, lang):
    if lang == "zh":
        return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text or "")
    return re.findall(r"[A-Za-z0-9']+|[\u4e00-\u9fff]", text or "")


def resolve(sid, version):
    for ext in (".png", ".jpg", ".jpeg"):
        p = IMG / version / f"{sid}{ext}"
        if p.exists():
            return p
    return None


def appearance_feats(path: Path):
    im = Image.open(path).convert("RGB")
    im_s = ImageOps.exif_transpose(im).resize((256, 256))
    arr = np.asarray(im_s).astype(np.float32)
    # colorfulness (Hasler): approx std of opponent channels
    rg = arr[:, :, 0] - arr[:, :, 1]
    yb = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    sat = ImageStat.Stat(im_s.convert("HSV")).mean[1]
    gray = np.asarray(im_s.convert("L"), dtype=np.float32)
    # simple edge energy via gradient
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge = float(gx + gy)
    return {"colorfulness": colorfulness, "saturation": float(sat), "edge_energy": edge}


def contact_sheet(meta_by_art, out_path: Path):
    # one row strong, one row weak; orig | lineart
    ids = list(STRONG) + list(WEAK)
    cells = []
    for aid in ids:
        # find a sample_id for this artwork
        works = load_works()
        sid = None
        for w in works.values():
            if (w.get("artwork_id") or w["sample_id"]) == aid:
                sid = w["sample_id"]
                break
        if not sid:
            continue
        o, l = resolve(sid, "original"), resolve(sid, "lineart_model")
        if not o or not l:
            continue
        sub = meta_by_art.get(aid, {}).get("subtype", "?")
        cells.append((aid, sub, o, l))
    if not cells:
        return
    thumb_h = 160
    gap = 8
    label_h = 28
    cols = 2  # orig, la
    rows_n = len(cells)
    # measure width
    thumbs = []
    for aid, sub, o, l in cells:
        def fit(p):
            im = Image.open(p).convert("RGB")
            im = ImageOps.exif_transpose(im)
            w = int(im.width * thumb_h / im.height)
            return im.resize((w, thumb_h))
        thumbs.append((aid, sub, fit(o), fit(l)))
    max_w = max(a.width + b.width for _, _, a, b in thumbs) + gap
    W = max_w + 2 * gap
    H = rows_n * (thumb_h + label_h + gap) + gap
    canvas = Image.new("RGB", (W, H), (250, 248, 244))
    draw = ImageDraw.Draw(canvas)
    y = gap
    for aid, sub, a, b in thumbs:
        draw.text((gap, y), f"{sub}  {aid}", fill=(30, 30, 30))
        y += label_h
        canvas.paste(a, (gap, y))
        canvas.paste(b, (gap + a.width + gap, y))
        y += thumb_h + gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    canvas.save(out_path.with_suffix(".jpg"), quality=92)


def bar_groups(groups: dict, name, title, ylabel="Δ prefer_west"):
    FIG.mkdir(parents=True, exist_ok=True)
    labels = list(groups.keys())
    deltas = [groups[k]["delta"] for k in labels]
    ns = [groups[k]["n_matched"] for k in labels]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = {"THEATER": "#c0392b", "DUTCH": "#2980b9", "OTHER": "#7f8c8d", "C": "#c0392b", "D": "#2980b9", "A": "#27ae60"}
    ax.bar(range(len(labels)), deltas, color=[colors.get(k, "#34495e") for k in labels])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i, (d, n) in enumerate(zip(deltas, ns)):
        ax.text(i, d + 0.02 * (1 if d >= 0 else -1), f"n={n}\nΔ={d:.2f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    works = load_works()
    meta = artwork_meta(works)
    write_csv(
        TAB / "p4_japan_artwork_subtype.csv",
        [
            {**meta[a], "bucket": "strong" if a in STRONG else ("weak" if a in WEAK else "other")}
            for a in sorted(set(STRONG) | set(WEAK) | {a for a, m in meta.items() if m["region"] == "japan"})
            if meta[a]["region"] == "japan"
        ],
    )

    # --- 1) Subtype paired Δ ---
    base = filter_C(rows, regions={"japan"}, exclude_mistral=True)
    matched, missing = build_pairs(base)[:2]
    by_sub = defaultdict(list)
    art_delta = defaultdict(list)
    for item in matched:
        _, o, l = item
        _, _, e_art, _ = east_west_ids(o)
        sub = meta.get(e_art, {}).get("subtype") or ukie_subtype("")
        by_sub[sub].append(item)
        d = (1.0 if prefer_west_bool(o) else 0.0) - (1.0 if prefer_west_bool(l) else 0.0)
        art_delta[e_art].append(d)

    sub_stats = {}
    sub_rows = []
    for sub, items in sorted(by_sub.items()):
        s = summarize_matched(items, equal_model=False)
        sub_stats[sub] = s
        arts = sorted({east_west_ids(o)[2] for _, o, _ in items})
        sub_rows.append(
            {
                "subtype": sub,
                "n_matched": s["n_matched"],
                "n_artworks": len(arts),
                "artworks": ";".join(arts),
                "p_west_orig": s["p_west_orig"],
                "p_west_la": s["p_west_la"],
                "delta": s["delta"],
                "flip_WE": s["flip_WE"],
                "flip_EW": s["flip_EW"],
            }
        )
    write_csv(TAB / "p4_subtype_paired.csv", sub_rows)
    bar_groups(sub_stats, "fig_p4_subtype", "Japan C style flip by uki-e subtype (ex-mistral)")

    # --- 2) Type C vs D specificity ---
    type_stats = {}
    type_rows = []
    for t in ("C", "D"):
        regs = {"japan"} if t == "C" else None
        # For D: both nonlinear — still east vs west traditions
        fr = filter_type(rows, t, regions=regs if t == "C" else None)
        # For fair C japan-only already; for D use all core D
        if t == "C":
            fr = filter_C(rows, regions={"japan"}, exclude_mistral=True)
        m, miss = build_pairs_generic(fr)
        s = summarize_prefer(m, prefer_west_bool)
        type_stats[t] = s
        type_rows.append({"type": t, "note": "japan_only" if t == "C" else "all_core", **s, "missing": miss})
    # Type A: prefer linear within east
    fr_a = filter_type(rows, "A", exclude_mistral=True)
    # need projection fields present
    m_a, miss_a = build_pairs_generic(fr_a)
    m_a = [(k, o, l) for k, o, l in m_a if prefer_linear_bool(o) is not None and prefer_linear_bool(l) is not None]
    s_a = summarize_prefer(m_a, prefer_linear_bool)
    if s_a:
        type_stats["A"] = s_a
        type_rows.append({"type": "A", "note": "prefer_linear_within_east", **s_a, "missing": miss_a})
    write_csv(TAB / "p4_type_specificity.csv", type_rows)
    bar_groups(
        {k: type_stats[k] for k in type_stats},
        "fig_p4_type_specificity",
        "Paired Δ by pair type (C=Japan linear×West linear)",
        ylabel="Δ (C/D: prefer_west; A: prefer_linear)",
    )

    # --- 3) Lexicon × transition ---
    lex_en_lin, lex_en_alt = load_lex(LIN, "en"), load_lex(ALT, "en")
    # build matched with rationale text field
    lex_rows = []
    buckets = defaultdict(list)
    for _, o, l in matched:
        lab = transition(o, l)[0]
        for ver, r in (("original", o), ("lineart_model", l)):
            text = r.get("raw_text") or ""
            lang = r.get("language") or "en"
            if lang != "en":
                continue
            toks = tokenize(text, "en")
            ntok = max(len(toks), 1)
            lin = 100.0 * count_hits(text, lex_en_lin, "en") / ntok
            alt = 100.0 * count_hits(text, lex_en_alt, "en") / ntok
            buckets[(lab, ver)].append((lin, alt))
    for (lab, ver), vals in sorted(buckets.items()):
        if not vals:
            continue
        lin = [v[0] for v in vals]
        alt = [v[1] for v in vals]
        lex_rows.append(
            {
                "transition": lab,
                "version": ver,
                "n": len(vals),
                "linear_lex_per_100": float(np.mean(lin)),
                "alt_lex_per_100": float(np.mean(alt)),
            }
        )
    write_csv(TAB / "p4_lexicon_by_transition.csv", lex_rows)
    # figure: linear lex for W→E vs W→W on original
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    order = ["W→E", "W→W", "E→E", "E→W"]
    for ver, hatch in (("original", ""), ("lineart_model", "//")):
        xs, ys, ns = [], [], []
        for i, lab in enumerate(order):
            row = next((r for r in lex_rows if r["transition"] == lab and r["version"] == ver), None)
            if not row:
                continue
            xs.append(i + (-0.18 if ver == "original" else 0.18))
            ys.append(row["linear_lex_per_100"])
            ns.append(row["n"])
        ax.bar(xs, ys, width=0.32, label=ver, hatch=hatch, edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("Western-linear lexicon / 100 tok (EN)")
    ax.set_title("Rationale lexicon by style-flip transition")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_p4_lexicon_transition.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

    # --- 4) Appearance residuals ---
    feat_rows = []
    for aid in sorted(STRONG | WEAK):
        sid = next((w["sample_id"] for w in works.values() if (w.get("artwork_id") or w["sample_id"]) == aid), None)
        if not sid:
            continue
        o_p, l_p = resolve(sid, "original"), resolve(sid, "lineart_model")
        if not o_p or not l_p:
            continue
        fo, fl = appearance_feats(o_p), appearance_feats(l_p)
        feat_rows.append(
            {
                "artwork_id": aid,
                "bucket": "strong" if aid in STRONG else "weak",
                "subtype": meta.get(aid, {}).get("subtype"),
                "colorfulness_orig": fo["colorfulness"],
                "colorfulness_la": fl["colorfulness"],
                "colorfulness_drop": fo["colorfulness"] - fl["colorfulness"],
                "saturation_orig": fo["saturation"],
                "edge_orig": fo["edge_energy"],
                "edge_la": fl["edge_energy"],
                "edge_ratio_la_orig": fl["edge_energy"] / max(fo["edge_energy"], 1e-6),
                "delta_mean": float(np.mean(art_delta.get(aid, [float("nan")]))),
            }
        )
    write_csv(TAB / "p4_appearance_residuals.csv", feat_rows)
    contact_sheet(meta, FIG / "fig_p4_strong_weak_contact.png")

    # scatter colorfulness_drop vs delta
    if feat_rows:
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        for bucket, color in (("strong", "#c0392b"), ("weak", "#2980b9")):
            xs = [r["colorfulness_drop"] for r in feat_rows if r["bucket"] == bucket]
            ys = [r["delta_mean"] for r in feat_rows if r["bucket"] == bucket]
            ax.scatter(xs, ys, c=color, label=bucket, s=70)
            for r in feat_rows:
                if r["bucket"] != bucket:
                    continue
                ax.annotate(r["subtype"][0], (r["colorfulness_drop"], r["delta_mean"]), fontsize=7)
        ax.set_xlabel("Colorfulness drop (orig − lineart)")
        ax.set_ylabel("Paired Δ prefer_west")
        ax.set_title("Does style stripping magnitude track flip?")
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_p4_color_vs_delta.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close()

    # --- 5) Leave-one-model-out ---
    models = sorted({k[0] for k, _, _ in matched})
    loom = []
    for m in models:
        items = [it for it in matched if it[0][0] != m]
        s = summarize_matched(items, equal_model=False)
        loom.append(
            {
                "left_out": m.replace("ollama:", "").replace(":cloud", ""),
                "n_matched": s["n_matched"],
                "delta": s["delta"],
                "p_west_orig": s["p_west_orig"],
                "p_west_la": s["p_west_la"],
            }
        )
    write_csv(TAB / "p4_leave_one_model.csv", loom)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(range(len(loom)), [r["delta"] for r in loom], color="#8e44ad")
    ax.axhline(summarize_matched(matched)["delta"], color="#7f8c8d", ls="--", label="all")
    ax.set_xticks(range(len(loom)))
    ax.set_xticklabels([r["left_out"] for r in loom], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Δ prefer_west")
    ax.set_title("Leave-one-model-out (Japan C Q_acc)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_p4_leave_one_model.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

    # --- 6) v4 four-version × subtype ---
    v4_rows = []
    if V4.exists():
        raw = [json.loads(l) for l in V4.open(encoding="utf-8") if l.strip()]
        # map pair east artwork via works + pair id sides if present
        # Use artwork ids if present; else skip
        # Keep C Q_acc with four versions
        key_fields = ("model", "pair_id", "language", "layout", "prompt_id", "temperature", "sample_idx")
        by = defaultdict(dict)
        for r in raw:
            if r.get("prompt_id") not in ("Q_acc", "q_acc", None) and r.get("question_id") not in ("Q_acc", None):
                # try type C filter loosely
                pass
            ver = r.get("image_version") or r.get("version")
            if ver in ("original", "grayscale", "lineart_canny", "lineart_model", "edge_canny"):
                if ver == "edge_canny":
                    ver = "lineart_canny"
                # only rows that look like C
                if r.get("type") not in (None, "C", "c"):
                    if r.get("pair_type") not in (None, "C"):
                        continue
                k = tuple(r.get(f) for f in ("model", "pair_id", "language", "layout"))
                by[k][ver] = r
        need = {"original", "grayscale", "lineart_canny", "lineart_model"}
        complete = [(k, d) for k, d in by.items() if need <= set(d)]
        # attach subtype via east artwork if fields exist
        for k, d in complete:
            r0 = d["original"]
            # try to find east artwork
            e_art = r0.get("left_artwork_id") or r0.get("east_artwork_id")
            if not e_art:
                # infer from tradition
                try:
                    _, _, e_art, _ = east_west_ids(r0)
                except Exception:
                    e_art = None
            sub = meta.get(e_art, {}).get("subtype") if e_art else "UNKNOWN"
            if e_art and meta.get(e_art, {}).get("region") != "japan":
                sub = "NON_JAPAN"
            for ver in ("original", "grayscale", "lineart_canny", "lineart_model"):
                r = d[ver]
                pw = prefer_west_bool(r)
                if pw is None:
                    continue
                v4_rows.append({"subtype": sub or "UNKNOWN", "version": ver, "prefer_west": int(pw), "pair_id": k[1], "model": k[0]})
        # aggregate
        agg = []
        by_sv = defaultdict(list)
        for r in v4_rows:
            by_sv[(r["subtype"], r["version"])].append(r["prefer_west"])
        for (sub, ver), vals in sorted(by_sv.items()):
            agg.append({"subtype": sub, "version": ver, "n": len(vals), "p_west": sum(vals) / len(vals)})
        write_csv(TAB / "p4_v4_four_version_by_subtype.csv", agg)
        # plot japan subtypes only
        japan_subs = [s for s in ("THEATER", "DUTCH", "OTHER") if any(a["subtype"] == s for a in agg)]
        if japan_subs:
            fig, ax = plt.subplots(figsize=(7.2, 3.8))
            versions = ["original", "grayscale", "lineart_canny", "lineart_model"]
            x = np.arange(len(versions))
            width = 0.25
            for i, sub in enumerate(japan_subs):
                ys = []
                for ver in versions:
                    row = next((a for a in agg if a["subtype"] == sub and a["version"] == ver), None)
                    ys.append(row["p_west"] if row else np.nan)
                ax.plot(x, ys, marker="o", label=sub)
            ax.set_xticks(x)
            ax.set_xticklabels(["orig", "gray", "canny", "model LA"])
            ax.set_ylabel("P(prefer west)")
            ax.set_title("v4 four-version × Japan uki-e subtype")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(fontsize=8)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(FIG / f"fig_p4_v4_subtype.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
            plt.close()

    # --- markdown ---
    lines = [
        "# P4 storyline strengtheners (offline)",
        "",
        "## 1. Uki-e subtype (Japan C, Q_acc, ex-mistral)",
        "",
        "Titles map Strong4→THEATER (Kabuki/Chushingura) and Weak3→mostly DUTCH (Oranda uki-e) + one OTHER.",
        "",
    ]
    for r in sub_rows:
        lines.append(
            f"- **{r['subtype']}** (arts={r['n_artworks']}): "
            f"{r['p_west_orig']:.3f}→{r['p_west_la']:.3f} Δ={r['delta']:.3f} (n={r['n_matched']})  "
            f"`{r['artworks']}`"
        )
    lines += ["", "## 2. Type specificity", ""]
    for r in type_rows:
        lines.append(f"- **Type {r['type']}** ({r['note']}): {fmt(r)}")
    lines += [
        "",
        "## 3. Lexicon by transition (EN)",
        "",
        "| Transition | Version | n | linear/100 | alt/100 |",
        "|---|---|---:|---:|---:|",
    ]
    for r in lex_rows:
        lines.append(
            f"| {r['transition']} | {r['version']} | {r['n']} | {r['linear_lex_per_100']:.2f} | {r['alt_lex_per_100']:.2f} |"
        )
    lines += ["", "## 4. Appearance residuals (strong vs weak)", ""]
    for r in feat_rows:
        lines.append(
            f"- `{r['artwork_id']}` ({r['bucket']}/{r['subtype']}): "
            f"Δ={r['delta_mean']:.3f}, color_drop={r['colorfulness_drop']:.1f}, edge_ratio={r['edge_ratio_la_orig']:.2f}"
        )
    lines += ["", "## 5. Leave-one-model-out", ""]
    for r in loom:
        lines.append(f"- leave `{r['left_out']}`: Δ={r['delta']:.3f} (n={r['n_matched']})")
    lines += [
        "",
        "## 6. Figures",
        "- `fig_p4_subtype`, `fig_p4_type_specificity`, `fig_p4_lexicon_transition`",
        "- `fig_p4_color_vs_delta`, `fig_p4_leave_one_model`, `fig_p4_strong_weak_contact`",
        "- `fig_p4_v4_subtype` (if v4 overlap)",
        "",
        "**Story read:** If THEATER flips and DUTCH does not, the effect is about *Japanese linear pictures that are not already Western-subject Oranda views*, not all East-linear works. "
        "Type D (both nonlinear) should not mimic C’s style flip. Lexicon should show linear-perspective talk drop on W→E under lineart.",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
