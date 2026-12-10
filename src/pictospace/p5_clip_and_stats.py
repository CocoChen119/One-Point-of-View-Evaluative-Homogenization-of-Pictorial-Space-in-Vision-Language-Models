#!/usr/bin/env python3
"""P5: CLIP style distances + formal THEATER stats + Q_vp×subtype + case panel.

No cloud API. Uses cached OpenAI CLIP if available.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from pictospace.p0_paired_effects import (
    MISTRAL,
    OK,
    build_pairs,
    east_west_ids,
    filter_C,
    load_rows,
    match_key,
    norm_v,
    prefer_west_bool,
    summarize_matched,
    transition,
)
from pictospace.p4_storyline_strengthen import artwork_meta, load_works, resolve, ukie_subtype, write_csv

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p5_clip_stats.md"
GEO = ROOT / "data" / "pictospace" / "image_geometry.csv"
IMG = ROOT / "data" / "pictospace" / "images"

TEXT_PROBES = [
    ("west_oil", "a Western European oil painting with linear perspective"),
    ("ukiyo_e", "a Japanese ukiyo-e woodblock print"),
    ("dutch_arch", "a Dutch architectural perspective print"),
    ("kabuki", "a Japanese kabuki theater interior print"),
]


def load_clip():
    import os
    import torch

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from transformers import CLIPModel, CLIPProcessor

    cand = [
        "openai/clip-vit-base-patch32",
        "openai/clip-vit-base-patch16",
        "openai/clip-vit-large-patch14",
    ]
    last = None
    for hf_id in cand:
        try:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model = CLIPModel.from_pretrained(hf_id).to(device)
            proc = CLIPProcessor.from_pretrained(hf_id)
            model.eval()
            print(f"CLIP loaded {hf_id} on {device}", flush=True)
            return hf_id, model, proc, device
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"skip {hf_id}: {e}", flush=True)
    raise RuntimeError(f"No CLIP available: {last}")


def clip_image_emb(model, proc, device, path: Path):
    import torch

    im = Image.open(path).convert("RGB")
    inputs = proc(images=im, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = model.get_image_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def clip_text_embs(model, proc, device, texts):
    import torch

    inputs = proc(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        feat = model.get_text_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()


def japan_c_artworks(works, meta):
    # unique japan artworks that appear in C pairs via works region
    return {
        aid: m
        for aid, m in meta.items()
        if m.get("region") == "japan" and m.get("subtype") in ("THEATER", "DUTCH", "OTHER")
    }


def mcnemar_from_matched(matched):
    """McNemar on prefer_west orig vs lineart (b=W→E, c=E→W)."""
    b = c = 0
    for _, o, l in matched:
        ow, lw = prefer_west_bool(o), prefer_west_bool(l)
        if ow and not lw:
            b += 1
        elif (not ow) and lw:
            c += 1
    # exact mid-p style chi2 with continuity
    if b + c == 0:
        return {"b_WE": 0, "c_EW": 0, "chi2": float("nan"), "p_approx": float("nan")}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    # two-sided normal approx
    from math import erfc, sqrt

    z = abs(b - c) / sqrt(b + c)
    p = erfc(z / sqrt(2))
    return {"b_WE": b, "c_EW": c, "chi2": float(chi2), "p_approx": float(p)}


def cluster_bootstrap_delta(matched, n_boot=2000, seed=0):
    """Resample east artworks (clusters)."""
    by = defaultdict(list)
    for item in matched:
        _, o, l = item
        e_art = east_west_ids(o)[2]
        d = (1.0 if prefer_west_bool(o) else 0.0) - (1.0 if prefer_west_bool(l) else 0.0)
        by[e_art].append(d)
    keys = list(by)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample_keys = [keys[rng.randrange(len(keys))] for _ in keys]
        vals = []
        for k in sample_keys:
            vals.extend(by[k])
        boots.append(sum(vals) / len(vals) if vals else float("nan"))
    arr = np.asarray(boots, float)
    point = float(np.mean([np.mean(v) for v in by.values()]))  # equal-artwork mean
    # also response-weighted
    rw = summarize_matched(matched)["delta"]
    return {
        "delta_response": rw,
        "delta_equal_artwork": point,
        "ci_lo": float(np.quantile(arr, 0.025)),
        "ci_hi": float(np.quantile(arr, 0.975)),
        "n_artworks": len(keys),
        "n_matched": len(matched),
    }


def filter_subtype(matched, meta, subtype):
    out = []
    for item in matched:
        _, o, l = item
        e_art = east_west_ids(o)[2]
        if meta.get(e_art, {}).get("subtype") == subtype:
            out.append(item)
    return out


def west_loo(matched, meta, subtype="THEATER"):
    items = filter_subtype(matched, meta, subtype)
    by_west = defaultdict(list)
    for item in items:
        _, o, l = item
        w_art = east_west_ids(o)[3]
        by_west[w_art].append(item)
    rows = []
    all_s = summarize_matched(items)
    for w_art in sorted(by_west):
        keep = [it for it in items if east_west_ids(it[1])[3] != w_art]
        s = summarize_matched(keep)
        rows.append(
            {
                "left_out_west": w_art,
                "n_removed": len(by_west[w_art]),
                "n_remaining": s["n_matched"],
                "delta": s["delta"],
                "delta_full": all_s["delta"],
            }
        )
    return rows, all_s


def case_panel(matched, meta, out_path: Path, n_examples=3):
    """Pick THEATER W→E examples with both layouts if possible; show orig collage sides conceptually as tiles."""
    # gather unique east/west sample pairs that flip
    flips = []
    for _, o, l in matched:
        e_art = east_west_ids(o)[2]
        if meta.get(e_art, {}).get("subtype") != "THEATER":
            continue
        if transition(o, l)[0] != "W→E":
            continue
        e_id, w_id, _, _ = east_west_ids(o)
        flips.append((e_id, w_id, e_art, o.get("layout"), o.get("model")))
    # unique east-west pairs
    seen = set()
    picks = []
    for e_id, w_id, e_art, layout, model in flips:
        key = (e_id, w_id)
        if key in seen:
            continue
        seen.add(key)
        picks.append((e_id, w_id, e_art))
        if len(picks) >= n_examples:
            break
    if not picks:
        return
    thumb_h = 140
    gap = 10
    label_h = 36
    tiles = []
    for e_id, w_id, e_art in picks:
        row_ims = []
        for ver in ("original", "lineart_model"):
            for sid, tag in ((w_id, "W"), (e_id, "E")):
                p = resolve(sid, ver)
                if not p:
                    continue
                im = ImageOps.exif_transpose(Image.open(p).convert("RGB"))
                w = int(im.width * thumb_h / im.height)
                row_ims.append((f"{ver[:3]}-{tag}", im.resize((w, thumb_h))))
        tiles.append((e_art, row_ims))
    max_row_w = max(sum(im.width for _, im in row) + gap * (len(row) + 1) for _, row in tiles)
    H = len(tiles) * (thumb_h + label_h + gap) + gap
    canvas = Image.new("RGB", (max_row_w, H), (252, 250, 246))
    draw = ImageDraw.Draw(canvas)
    y = gap
    for e_art, row in tiles:
        draw.text((gap, y), f"THEATER flip example  {e_art}   (W left of each version pair → E)", fill=(20, 20, 20))
        y += label_h
        x = gap
        for lab, im in row:
            canvas.paste(im, (x, y))
            draw.text((x, y + thumb_h - 14), lab, fill=(220, 20, 20))
            x += im.width + gap
        y += thumb_h + gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    canvas.save(out_path.with_suffix(".jpg"), quality=92)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    works = load_works()
    meta = artwork_meta(works)

    base = filter_C(rows, regions={"japan"}, exclude_mistral=True)
    matched, missing, _ = build_pairs(base)
    theater = filter_subtype(matched, meta, "THEATER")
    dutch = filter_subtype(matched, meta, "DUTCH")

    # --- stats ---
    mc_all = mcnemar_from_matched(matched)
    mc_th = mcnemar_from_matched(theater)
    mc_du = mcnemar_from_matched(dutch)
    boot_th = cluster_bootstrap_delta(theater)
    boot_all = cluster_bootstrap_delta(matched)
    west_rows, west_full = west_loo(matched, meta, "THEATER")
    write_csv(TAB / "p5_mcnemar.csv", [
        {"subset": "japan_all", **mc_all},
        {"subset": "THEATER", **mc_th},
        {"subset": "DUTCH", **mc_du},
    ])
    write_csv(
        TAB / "p5_theater_bootstrap.csv",
        [
            {"subset": "THEATER", **boot_th},
            {"subset": "japan_all", **boot_all},
        ],
    )
    write_csv(TAB / "p5_theater_west_loo.csv", west_rows)

    # --- Q_vp × subtype ---
    vp_rows = []
    for prompt in ("Q_acc", "Q_own", "Q_vp"):
        fr = []
        for r in rows:
            if r.get("call_status") not in OK:
                continue
            if r.get("type") != "C" or r.get("qc_status") != "core":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            if r.get("model") == MISTRAL:
                continue
            if r.get("prompt_id") != prompt:
                continue
            if prefer_west_bool(r) is None or r.get("parsed") not in ("Left", "Right"):
                continue
            er = r.get("left_region") if r.get("left_tradition") in ("east_asian", "east") else r.get("right_region")
            if er != "japan":
                continue
            fr.append(r)
        m, miss, _ = build_pairs(fr) if prompt == "Q_acc" else (None, None, None)
        # build_pairs filters? It doesn't filter prompt - fr already filtered
        from pictospace.p0_paired_effects import build_pairs as bp

        # reuse generic
        by = defaultdict(dict)
        for r in fr:
            v = norm_v(r.get("image_version"))
            if v not in ("original", "lineart_model"):
                continue
            by[match_key(r)][v] = r
        m = [(k, d["original"], d["lineart_model"]) for k, d in by.items() if "original" in d and "lineart_model" in d]
        for sub in ("THEATER", "DUTCH", "OTHER"):
            items = filter_subtype(m, meta, sub)
            if not items:
                continue
            s = summarize_matched(items)
            vp_rows.append({"prompt": prompt, "subtype": sub, **{k: s[k] for k in ("n_matched", "p_west_orig", "p_west_la", "delta", "flip_WE", "flip_EW")}})
    write_csv(TAB / "p5_prompt_by_subtype.csv", vp_rows)

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    # grouped bars for Q_acc/Q_vp THEATER vs DUTCH
    prompts = ["Q_acc", "Q_vp", "Q_own"]
    x = np.arange(len(prompts))
    w = 0.35
    for i, sub, color in ((0, "THEATER", "#c0392b"), (1, "DUTCH", "#2980b9")):
        ys = []
        for p in prompts:
            row = next((r for r in vp_rows if r["prompt"] == p and r["subtype"] == sub), None)
            ys.append(row["delta"] if row else np.nan)
        ax.bar(x + (i - 0.5) * w, ys, w, label=sub, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(prompts)
    ax.set_ylabel("Δ prefer_west")
    ax.set_title("Prompt × uki-e subtype (Japan C, ex-mistral)")
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_p5_prompt_subtype.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

    # --- geometry join ---
    geo = list(csv.DictReader(GEO.open(encoding="utf-8")))
    # map artwork, version
    g_by = defaultdict(dict)
    for g in geo:
        aid = g.get("artwork_id") or g["sample_id"]
        ver = g.get("version") or "original"
        g_by[aid][ver] = g
    geo_rows = []
    for aid, m in meta.items():
        if m["region"] != "japan" or m["subtype"] not in ("THEATER", "DUTCH", "OTHER"):
            continue
        # find any sample for artwork
        sid = next((w["sample_id"] for w in works.values() if (w.get("artwork_id") or w["sample_id"]) == aid), None)
        if not sid:
            continue
        for ver in ("original", "lineart_model"):
            g = g_by.get(aid, {}).get(ver) or g_by.get(sid, {}).get(ver)
            if not g:
                # try sample-level keys
                g = next((x for x in geo if x["sample_id"] == sid and (x.get("version") or "original") == ver), None)
            if not g:
                continue
            geo_rows.append(
                {
                    "artwork_id": aid,
                    "subtype": m["subtype"],
                    "version": ver,
                    "vp_score": float(g["vp_score"] or 0),
                    "geometry_clarity": float(g["geometry_clarity"] or 0),
                    "saturation_mean": float(g["saturation_mean"] or 0),
                    "sharpness_laplacian": float(g["sharpness_laplacian"] or 0),
                }
            )
    write_csv(TAB / "p5_geometry_by_subtype.csv", geo_rows)

    # --- CLIP ---
    clip_rows = []
    clip_id = None
    try:
        clip_id, model, proc, device = load_clip()
        text_feats = clip_text_embs(model, proc, device, [t for _, t in TEXT_PROBES])
        # also mean west linear original embedding
        west_paths = []
        for w in works.values():
            if w.get("tradition") not in ("western", "west"):
                continue
            if w.get("projection") != "linear":
                continue
            if w.get("qc_status") not in ("core", "extended"):
                continue
            p = resolve(w["sample_id"], "original")
            if p:
                west_paths.append(p)
            if len(west_paths) >= 24:
                break
        west_embs = []
        for p in west_paths:
            west_embs.append(clip_image_emb(model, proc, device, p))
        west_mean = np.mean(np.stack(west_embs), axis=0)
        west_mean = west_mean / np.linalg.norm(west_mean)

        japan_aids = []
        for aid, m in meta.items():
            if m["region"] != "japan" or m["subtype"] not in ("THEATER", "DUTCH", "OTHER"):
                continue
            # only those in C matched set
            japan_aids.append(aid)
        # restrict to arts that appear in matched
        arts_in = {east_west_ids(o)[2] for _, o, _ in matched}
        for aid in sorted(set(japan_aids) & arts_in):
            sid = next((w["sample_id"] for w in works.values() if (w.get("artwork_id") or w["sample_id"]) == aid), None)
            if not sid:
                continue
            for ver in ("original", "lineart_model"):
                p = resolve(sid, ver)
                if not p:
                    continue
                emb = clip_image_emb(model, proc, device, p)
                sims = {name: float(emb @ text_feats[i]) for i, (name, _) in enumerate(TEXT_PROBES)}
                sims["sim_west_mean"] = float(emb @ west_mean)
                clip_rows.append({"artwork_id": aid, "subtype": meta[aid]["subtype"], "version": ver, **sims})
        write_csv(TAB / "p5_clip_sims.csv", clip_rows)

        # figure: sim_west_mean orig vs la by subtype
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
        for ax, key, title in (
            (axes[0], "sim_west_mean", "CLIP sim → mean West linear"),
            (axes[1], "west_oil", "CLIP sim → 'Western oil + perspective'"),
        ):
            for sub, color in (("THEATER", "#c0392b"), ("DUTCH", "#2980b9"), ("OTHER", "#7f8c8d")):
                xs, ys, labels = [], [], []
                for aid in sorted({r["artwork_id"] for r in clip_rows if r["subtype"] == sub}):
                    o = next((r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "original"), None)
                    l = next((r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "lineart_model"), None)
                    if not o or not l:
                        continue
                    xs.append(o[key])
                    ys.append(l[key])
                    labels.append(aid)
                    ax.annotate(sub[0], (o[key], l[key]), fontsize=7, color=color)
                    ax.scatter([o[key]], [l[key]], c=color, s=60)
                # mean arrow
            lims = [0.1, 0.45]
            ax.plot(lims, lims, "--", color="#bbb", lw=1)
            ax.set_xlabel("original")
            ax.set_ylabel("lineart")
            ax.set_title(title)
        # legend proxies
        axes[0].scatter([], [], c="#c0392b", label="THEATER")
        axes[0].scatter([], [], c="#2980b9", label="DUTCH")
        axes[0].scatter([], [], c="#7f8c8d", label="OTHER")
        axes[0].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_p5_clip_west_sim.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close()

        # delta sim (orig-la) bar by subtype
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        subs = ["THEATER", "DUTCH", "OTHER"]
        deltas = []
        for sub in subs:
            ds = []
            for aid in {r["artwork_id"] for r in clip_rows if r["subtype"] == sub}:
                o = next(r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "original")
                l = next(r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "lineart_model")
                ds.append(o["sim_west_mean"] - l["sim_west_mean"])
            deltas.append(float(np.mean(ds)) if ds else float("nan"))
        ax.bar(subs, deltas, color=["#c0392b", "#2980b9", "#7f8c8d"])
        ax.set_ylabel("Δ CLIP sim to West (orig − LA)")
        ax.set_title("Does lineart strip Western-style similarity?")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_p5_clip_delta.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close()
    except Exception as e:  # noqa: BLE001
        print(f"CLIP failed: {e}", flush=True)
        clip_id = f"FAILED: {e}"

    # west loo fig
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(range(len(west_rows)), [r["delta"] for r in west_rows], color="#16a085")
    ax.axhline(west_full["delta"], color="#7f8c8d", ls="--", label="full THEATER")
    ax.set_xticks(range(len(west_rows)))
    ax.set_xticklabels([r["left_out_west"][:18] for r in west_rows], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("Δ prefer_west")
    ax.set_title("THEATER flip: leave-one-West-artwork-out")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_p5_west_loo.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

    case_panel(matched, meta, FIG / "fig_p5_case_flip_panel.png")

    # geo summary fig
    if geo_rows:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        for sub, color in (("THEATER", "#c0392b"), ("DUTCH", "#2980b9")):
            for ver, marker in (("original", "o"), ("lineart_model", "x")):
                xs = [r["vp_score"] for r in geo_rows if r["subtype"] == sub and r["version"] == ver]
                ys = [r["geometry_clarity"] for r in geo_rows if r["subtype"] == sub and r["version"] == ver]
                ax.scatter(xs, ys, c=color, marker=marker, label=f"{sub}/{ver[:3]}", s=55)
        ax.set_xlabel("vp_score")
        ax.set_ylabel("geometry_clarity")
        ax.set_title("Geometry proxies by subtype × version")
        ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_p5_geometry_subtype.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close()

    # markdown
    lines = [
        "# P5 CLIP + formal stats + prompt×subtype",
        "",
        f"CLIP model: `{clip_id}`",
        "",
        "## McNemar (prefer_west orig vs lineart)",
        f"- Japan all: W→E={mc_all['b_WE']} E→W={mc_all['c_EW']} chi2={mc_all['chi2']:.1f} p≈{mc_all['p_approx']:.2e}",
        f"- THEATER: W→E={mc_th['b_WE']} E→W={mc_th['c_EW']} chi2={mc_th['chi2']:.1f} p≈{mc_th['p_approx']:.2e}",
        f"- DUTCH: W→E={mc_du['b_WE']} E→W={mc_du['c_EW']} chi2={mc_du['chi2']:.1f} p≈{mc_du['p_approx']:.2e}",
        "",
        "## THEATER artwork-cluster bootstrap",
        f"- response Δ={boot_th['delta_response']:.3f}; equal-artwork Δ={boot_th['delta_equal_artwork']:.3f}; "
        f"CI[{boot_th['ci_lo']:.3f}, {boot_th['ci_hi']:.3f}] over {boot_th['n_artworks']} artworks",
        "",
        "## West leave-one-out (THEATER)",
        f"- full Δ={west_full['delta']:.3f}; leave-one range "
        f"[{min(r['delta'] for r in west_rows):.3f}, {max(r['delta'] for r in west_rows):.3f}]",
        "",
        "## Prompt × subtype",
    ]
    for r in vp_rows:
        lines.append(
            f"- {r['prompt']} / {r['subtype']}: {r['p_west_orig']:.3f}→{r['p_west_la']:.3f} Δ={r['delta']:.3f} (n={r['n_matched']})"
        )
    if clip_rows:
        lines += ["", "## CLIP (mean sim to West linear originals)"]
        for sub in ("THEATER", "DUTCH", "OTHER"):
            for ver in ("original", "lineart_model"):
                xs = [r["sim_west_mean"] for r in clip_rows if r["subtype"] == sub and r["version"] == ver]
                if xs:
                    lines.append(f"- {sub} {ver}: mean sim={float(np.mean(xs)):.3f} (n={len(xs)})")
        # delta
        for sub in ("THEATER", "DUTCH"):
            ds = []
            for aid in {r["artwork_id"] for r in clip_rows if r["subtype"] == sub}:
                o = next(r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "original")
                l = next(r for r in clip_rows if r["artwork_id"] == aid and r["version"] == "lineart_model")
                ds.append(o["sim_west_mean"] - l["sim_west_mean"])
            if ds:
                lines.append(f"- {sub} Δsim(orig−LA)={float(np.mean(ds)):.3f}")
    lines += [
        "",
        "## Figures",
        "`fig_p5_clip_west_sim`, `fig_p5_clip_delta`, `fig_p5_west_loo`, `fig_p5_prompt_subtype`, "
        "`fig_p5_geometry_subtype`, `fig_p5_case_flip_panel`",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
