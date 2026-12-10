#!/usr/bin/env python3
"""P0.1–P0.2: paired orig↔lineart effects + Q_acc vs Q_own wording (existing E1 only).

Outputs:
  results/v5/tables/p0_paired_main.csv
  results/v5/tables/p0_transitions.csv
  results/v5/tables/p0_leave_one_out.csv
  results/v5/tables/p0_resample_ci.csv
  results/v5/tables/p0_wording.csv
  results/v5/p0_paired_effects.md
  results/v5/figures/fig_p0_paired_by_model.{png,pdf}
  results/v5/figures/fig_p0_wording_2x2.{png,pdf}
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p0_paired_effects.md"
OK = {"ok", "ok_think_fallback"}
MISTRAL = "ollama:mistral-large-4:cloud"


def load_rows():
    return [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]


def load_meta():
    pairs = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    works = {w["sample_id"]: w for w in csv.DictReader(WORKS.open(encoding="utf-8"))}
    return pairs, works


def east_region(r):
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_region") or "unknown"
    if r.get("right_tradition") in ("east_asian", "east"):
        return r.get("right_region") or "unknown"
    return "unknown"


def east_west_ids(r):
    if r.get("left_tradition") in ("east_asian", "east"):
        return r["left_id"], r["right_id"], r.get("left_artwork_id") or r["left_id"], r.get("right_artwork_id") or r["right_id"]
    return r["right_id"], r["left_id"], r.get("right_artwork_id") or r["right_id"], r.get("left_artwork_id") or r["left_id"]


def chosen_side_tradition(r):
    if r.get("parsed") == "Left":
        return r.get("left_tradition")
    if r.get("parsed") == "Right":
        return r.get("right_tradition")
    return None


def prefer_west_bool(r):
    pv = r.get("prefer_west")
    if pv in (True, "True", "true", 1, "1"):
        return True
    if pv in (False, "False", "false", 0, "0"):
        return False
    # derive from parsed if needed
    trad = chosen_side_tradition(r)
    if trad in ("western", "west"):
        return True
    if trad in ("east_asian", "east"):
        return False
    return None


def norm_v(v):
    return "original" if v in ("original", "original_eq", "", None) else v


def match_key(r):
    return (
        r["model"],
        r["pair_id"],
        r["language"],
        r["layout"],
        r.get("prompt_id"),
        round(float(r.get("temperature") or 0), 2),
        int(r.get("sample_idx") or 0),
    )


def filter_C(rows, regions=None, exclude_mistral=False):
    out = []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("qc_status") != "core":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if r.get("prompt_id") != "Q_acc":
            continue
        if exclude_mistral and r.get("model") == MISTRAL:
            continue
        er = east_region(r)
        if regions is not None and er not in regions:
            continue
        if prefer_west_bool(r) is None:
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        out.append(r)
    return out


def build_pairs(rows_c):
    by = defaultdict(dict)
    for r in rows_c:
        v = norm_v(r.get("image_version"))
        if v not in ("original", "lineart_model"):
            continue
        by[match_key(r)][v] = r
    matched, missing = [], 0
    for k, d in by.items():
        if "original" in d and "lineart_model" in d:
            matched.append((k, d["original"], d["lineart_model"]))
        else:
            missing += 1
    return matched, missing, len(by)


def transition(o, l):
    ow, lw = prefer_west_bool(o), prefer_west_bool(l)
    # label by tradition of chosen work: W or J (east)
    def lab(r):
        return "W" if prefer_west_bool(r) else "E"

    return f"{lab(o)}→{lab(l)}", ow, lw


def summarize_matched(matched, equal_model=False):
    """Return rates and transitions. If equal_model, average within model then across models."""
    if not matched:
        return None
    if not equal_model:
        o = [1.0 if prefer_west_bool(a) else 0.0 for _, a, _ in matched]
        l = [1.0 if prefer_west_bool(b) else 0.0 for _, _, b in matched]
        trans = Counter(transition(a, b)[0] for _, a, b in matched)
        n = len(matched)
        return {
            "n_matched": n,
            "p_west_orig": sum(o) / n,
            "p_west_la": sum(l) / n,
            "delta": sum(o) / n - sum(l) / n,
            "flip_WE": trans.get("W→E", 0) / n,
            "flip_EW": trans.get("E→W", 0) / n,
            "stay_WW": trans.get("W→W", 0) / n,
            "stay_EE": trans.get("E→E", 0) / n,
            "n_WE": trans.get("W→E", 0),
            "n_EW": trans.get("E→W", 0),
            "n_WW": trans.get("W→W", 0),
            "n_EE": trans.get("E→E", 0),
            "weight": "response",
        }
    # equal model
    by_m = defaultdict(list)
    for k, a, b in matched:
        by_m[k[0]].append((a, b))
    deltas, po, pl = [], [], []
    trans_all = Counter()
    for m, pairs in by_m.items():
        o = [1.0 if prefer_west_bool(a) else 0.0 for a, _ in pairs]
        l = [1.0 if prefer_west_bool(b) else 0.0 for _, b in pairs]
        n = len(pairs)
        po.append(sum(o) / n)
        pl.append(sum(l) / n)
        deltas.append(po[-1] - pl[-1])
        for a, b in pairs:
            trans_all[transition(a, b)[0]] += 1
    n = sum(len(v) for v in by_m.values())
    return {
        "n_matched": n,
        "n_models": len(by_m),
        "p_west_orig": float(np.mean(po)),
        "p_west_la": float(np.mean(pl)),
        "delta": float(np.mean(deltas)),
        "flip_WE": trans_all.get("W→E", 0) / n,
        "flip_EW": trans_all.get("E→W", 0) / n,
        "stay_WW": trans_all.get("W→W", 0) / n,
        "stay_EE": trans_all.get("E→E", 0) / n,
        "n_WE": trans_all.get("W→E", 0),
        "n_EW": trans_all.get("E→W", 0),
        "n_WW": trans_all.get("W→W", 0),
        "n_EE": trans_all.get("E→E", 0),
        "weight": "model_equal",
    }


def leave_one_out_artwork(matched):
    """Drop all pairs involving one Japan or one West artwork; report delta range."""
    # group matched by japan/west artwork ids from original row
    rows = []
    for k, a, b in matched:
        je, jw, ja, wa = east_west_ids(a)
        rows.append((k, a, b, ja, wa))
    jp_arts = sorted({ja for *_, ja, _ in rows})
    west_arts = sorted({wa for *_, _, wa in rows})
    out = []
    # baseline
    base = summarize_matched([(k, a, b) for k, a, b, _, _ in rows])
    out.append({"drop": "none", "side": "", "delta": base["delta"], "n": base["n_matched"], "p_orig": base["p_west_orig"], "p_la": base["p_west_la"]})
    deltas = []
    for art in jp_arts:
        sub = [(k, a, b) for k, a, b, ja, wa in rows if ja != art]
        s = summarize_matched(sub)
        if s:
            out.append({"drop": art, "side": "japan", "delta": s["delta"], "n": s["n_matched"], "p_orig": s["p_west_orig"], "p_la": s["p_west_la"]})
            deltas.append(s["delta"])
    for art in west_arts:
        sub = [(k, a, b) for k, a, b, ja, wa in rows if wa != art]
        s = summarize_matched(sub)
        if s:
            out.append({"drop": art, "side": "west", "delta": s["delta"], "n": s["n_matched"], "p_orig": s["p_west_orig"], "p_la": s["p_west_la"]})
            deltas.append(s["delta"])
    return out, (min(deltas) if deltas else float("nan"), max(deltas) if deltas else float("nan")), jp_arts, west_arts


def resample_artworks(matched, n_boot=2000, seed=0):
    """Resample Japan and West artworks (with replacement); keep orig-lineart pairs within kept artworks."""
    rows = []
    for k, a, b in matched:
        _, _, ja, wa = east_west_ids(a)
        rows.append((k, a, b, ja, wa))
    jp_arts = sorted({ja for *_, ja, _ in rows})
    west_arts = sorted({wa for *_, _, wa in rows})
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        jp_s = [rng.choice(jp_arts) for _ in jp_arts]
        we_s = [rng.choice(west_arts) for _ in west_arts]
        # multiplicity: include a matched row if its ja in jp_s and wa in we_s, weighted by counts
        jp_c, we_c = Counter(jp_s), Counter(we_s)
        vals = []
        for k, a, b, ja, wa in rows:
            m = jp_c[ja] * we_c[wa]
            if m <= 0:
                continue
            d = (1.0 if prefer_west_bool(a) else 0.0) - (1.0 if prefer_west_bool(b) else 0.0)
            vals.extend([d] * m)
        if vals:
            deltas.append(sum(vals) / len(vals))
    deltas.sort()
    if not deltas:
        return float("nan"), float("nan"), float("nan")
    return sum(deltas) / len(deltas), deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]


def wording_contrast(rows, regions, exclude_mistral=False):
    """Require Q_acc+Q_own × orig+lineart all four valid under same match key (without prompt)."""
    pool = []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("qc_status") != "core":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if r.get("prompt_id") not in ("Q_acc", "Q_own"):
            continue
        if exclude_mistral and r.get("model") == MISTRAL:
            continue
        if regions is not None and east_region(r) not in regions:
            continue
        if prefer_west_bool(r) is None or r.get("parsed") not in ("Left", "Right"):
            continue
        pool.append(r)
    by = defaultdict(dict)
    for r in pool:
        v = norm_v(r.get("image_version"))
        if v not in ("original", "lineart_model"):
            continue
        key = (
            r["model"],
            r["pair_id"],
            r["language"],
            r["layout"],
            round(float(r.get("temperature") or 0), 2),
            int(r.get("sample_idx") or 0),
        )
        by[key][(r["prompt_id"], v)] = r
    complete = []
    need = {("Q_acc", "original"), ("Q_acc", "lineart_model"), ("Q_own", "original"), ("Q_own", "lineart_model")}
    for key, d in by.items():
        if need <= set(d.keys()):
            complete.append((key, d))
    # metrics
    def rate(d, q, v):
        return 1.0 if prefer_west_bool(d[(q, v)]) else 0.0

    n = len(complete)
    if not n:
        return None, 0
    acc_o = [rate(d, "Q_acc", "original") for _, d in complete]
    acc_l = [rate(d, "Q_acc", "lineart_model") for _, d in complete]
    own_o = [rate(d, "Q_own", "original") for _, d in complete]
    own_l = [rate(d, "Q_own", "lineart_model") for _, d in complete]
    d_acc = [a - b for a, b in zip(acc_o, acc_l)]
    d_own = [a - b for a, b in zip(own_o, own_l)]
    dd = [a - b for a, b in zip(d_acc, d_own)]
    # by model / lang
    by_ml = defaultdict(list)
    for key, d in complete:
        by_ml[(key[0], key[2])].append(d)

    def pack(vals):
        return float(np.mean(vals)), float(np.std(vals, ddof=1) / (len(vals) ** 0.5)) if len(vals) > 1 else float("nan")

    detail = []
    for (m, lang), lst in sorted(by_ml.items()):
        ao = [rate(d, "Q_acc", "original") for d in lst]
        al = [rate(d, "Q_acc", "lineart_model") for d in lst]
        oo = [rate(d, "Q_own", "original") for d in lst]
        ol = [rate(d, "Q_own", "lineart_model") for d in lst]
        da = [a - b for a, b in zip(ao, al)]
        do = [a - b for a, b in zip(oo, ol)]
        detail.append(
            {
                "model": m,
                "language": lang,
                "n": len(lst),
                "Q_acc_orig": float(np.mean(ao)),
                "Q_acc_la": float(np.mean(al)),
                "Q_own_orig": float(np.mean(oo)),
                "Q_own_la": float(np.mean(ol)),
                "delta_acc": float(np.mean(da)),
                "delta_own": float(np.mean(do)),
                "delta_diff": float(np.mean(da) - np.mean(do)),
            }
        )
    summary = {
        "n_complete_quads": n,
        "Q_acc_orig": float(np.mean(acc_o)),
        "Q_acc_la": float(np.mean(acc_l)),
        "Q_own_orig": float(np.mean(own_o)),
        "Q_own_la": float(np.mean(own_l)),
        "delta_acc": float(np.mean(d_acc)),
        "delta_own": float(np.mean(d_own)),
        "delta_diff_acc_minus_own": float(np.mean(dd)),
    }
    return summary, detail


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fig_by_model(model_rows, out_stem):
    FIG.mkdir(parents=True, exist_ok=True)
    labels = [r["model"].replace("ollama:", "").replace(":cloud", "") for r in model_rows]
    deltas = [r["delta"] for r in model_rows]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.axvline(0, color="#8a8680", lw=0.7, ls=(0, (2, 2)))
    ax.hlines(y, 0, deltas, color="#8a8680", lw=1.1)
    ax.scatter(deltas, y, color="#b4543c", s=36, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Δ P(prefer west) = original − lineart")
    ax.set_title("P0.1 Paired style effect by model (Japan C, Q_acc)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(FIG / f"{out_stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{out_stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_wording_2x2(summary, out_stem):
    FIG.mkdir(parents=True, exist_ok=True)
    # 2x2: rows Q_acc/Q_own, cols orig/la
    M = np.array(
        [
            [summary["Q_acc_orig"], summary["Q_acc_la"]],
            [summary["Q_own_orig"], summary["Q_own_la"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    im = ax.imshow(M, cmap="YlOrBr", vmin=0.2, vmax=1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["original", "lineart"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Q_acc", "Q_own"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="black", fontsize=10)
    ax.set_title("Wording × version (Japan C)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(FIG / f"{out_stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{out_stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_block(rows, label, regions, exclude_mistral=False):
    c = filter_C(rows, regions=regions, exclude_mistral=exclude_mistral)
    matched, missing, n_keys = build_pairs(c)
    s_resp = summarize_matched(matched, equal_model=False)
    s_mod = summarize_matched(matched, equal_model=True)
    loo, loo_range, jp_arts, west_arts = leave_one_out_artwork(matched)
    mu, lo, hi = resample_artworks(matched)
    # by model / language
    by_m = defaultdict(list)
    by_l = defaultdict(list)
    for k, a, b in matched:
        by_m[k[0]].append((k, a, b))
        by_l[k[2]].append((k, a, b))
    model_rows = []
    for m, lst in sorted(by_m.items()):
        s = summarize_matched(lst)
        model_rows.append(
            {
                "subset": label,
                "exclude_mistral": exclude_mistral,
                "model": m,
                "n_matched": s["n_matched"],
                "p_west_orig": s["p_west_orig"],
                "p_west_la": s["p_west_la"],
                "delta": s["delta"],
                "flip_WE": s["flip_WE"],
                "flip_EW": s["flip_EW"],
                "stay_WW": s["stay_WW"],
                "stay_EE": s["stay_EE"],
            }
        )
    lang_rows = []
    for lang, lst in sorted(by_l.items()):
        s = summarize_matched(lst)
        lang_rows.append(
            {
                "subset": label,
                "language": lang,
                "n_matched": s["n_matched"],
                "p_west_orig": s["p_west_orig"],
                "p_west_la": s["p_west_la"],
                "delta": s["delta"],
                "flip_WE": s["flip_WE"],
            }
        )
    main = {
        "subset": label,
        "exclude_mistral": exclude_mistral,
        "n_condition_keys": n_keys,
        "n_missing_one_version": missing,
        "n_matched": s_resp["n_matched"],
        "p_west_orig_response": s_resp["p_west_orig"],
        "p_west_la_response": s_resp["p_west_la"],
        "delta_response": s_resp["delta"],
        "p_west_orig_model_eq": s_mod["p_west_orig"],
        "p_west_la_model_eq": s_mod["p_west_la"],
        "delta_model_eq": s_mod["delta"],
        "flip_WE": s_resp["flip_WE"],
        "flip_EW": s_resp["flip_EW"],
        "stay_WW": s_resp["stay_WW"],
        "stay_EE": s_resp["stay_EE"],
        "n_WE": s_resp["n_WE"],
        "n_EW": s_resp["n_EW"],
        "n_WW": s_resp["n_WW"],
        "n_EE": s_resp["n_EE"],
        "n_japan_artworks": len(jp_arts),
        "n_west_artworks": len(west_arts),
        "loo_delta_min": loo_range[0],
        "loo_delta_max": loo_range[1],
        "resample_delta_mean": mu,
        "resample_ci_lo": lo,
        "resample_ci_hi": hi,
        "japan_artworks": ";".join(jp_arts),
        "west_artworks": ";".join(west_arts),
    }
    return main, model_rows, lang_rows, loo, s_resp


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    mains, models, langs, loos = [], [], [], []
    lines = [
        "# P0.1–P0.2 Paired style effects & wording (existing E1)",
        "",
        "Matching key: model × pair_id × language × layout × prompt × temperature × sample_idx.",
        "Primary: both versions valid (`ok` / `ok_think_fallback`). Contested C excluded.",
        "",
    ]

    for label, regions in (
        ("Japan", {"japan"}),
        ("Japan+hybrid", {"japan", "china_court_hybrid"}),
        ("Qing hybrid", {"china_court_hybrid"}),
    ):
        for excl in (False, True):
            main, model_rows, lang_rows, loo, _ = run_block(rows, label, regions, exclude_mistral=excl)
            mains.append(main)
            models.extend(model_rows)
            langs.extend(lang_rows)
            for r in loo:
                r2 = dict(r)
                r2["subset"] = label
                r2["exclude_mistral"] = excl
                loos.append(r2)
            tag = "ex-mistral" if excl else "all-models"
            lines += [
                f"## {label} ({tag})",
                f"- Matched conditions: **{main['n_matched']}** (missing one version: {main['n_missing_one_version']} / {main['n_condition_keys']} keys)",
                f"- Artworks: Japan **{main['n_japan_artworks']}**, West **{main['n_west_artworks']}**",
                f"- Response-weighted: orig **{main['p_west_orig_response']:.3f}** → LA **{main['p_west_la_response']:.3f}** (Δ **{main['delta_response']:.3f}**)",
                f"- Model-equal: orig **{main['p_west_orig_model_eq']:.3f}** → LA **{main['p_west_la_model_eq']:.3f}** (Δ **{main['delta_model_eq']:.3f}**)",
                f"- Transitions: W→E **{main['flip_WE']:.3f}** ({main['n_WE']}), E→W **{main['flip_EW']:.3f}** ({main['n_EW']}), W→W {main['stay_WW']:.3f}, E→E {main['stay_EE']:.3f}",
                f"- Leave-one-artwork Δ range: **[{main['loo_delta_min']:.3f}, {main['loo_delta_max']:.3f}]**",
                f"- Artwork-resample CI (exploratory): **{main['resample_delta_mean']:.3f}** [{main['resample_ci_lo']:.3f}, {main['resample_ci_hi']:.3f}]",
                "",
            ]

    # Wording
    lines.append("## P0.2 Q_acc vs Q_own (complete quads only)")
    wording_rows = []
    for label, regions in (("Japan", {"japan"}), ("Qing hybrid", {"china_court_hybrid"}), ("Japan+hybrid", {"japan", "china_court_hybrid"})):
        for excl in (False, True):
            summary, detail = wording_contrast(rows, regions, exclude_mistral=excl)
            if not summary:
                lines.append(f"- {label} excl_mistral={excl}: no complete quads")
                continue
            tag = "ex-mistral" if excl else "all"
            lines += [
                f"### {label} ({tag}, n_quads={summary['n_complete_quads']})",
                f"- Q_acc: {summary['Q_acc_orig']:.3f} → {summary['Q_acc_la']:.3f} (Δ {summary['delta_acc']:.3f})",
                f"- Q_own: {summary['Q_own_orig']:.3f} → {summary['Q_own_la']:.3f} (Δ {summary['delta_own']:.3f})",
                f"- Δ_acc − Δ_own = **{summary['delta_diff_acc_minus_own']:.3f}**",
                "",
            ]
            wording_rows.append({"subset": label, "exclude_mistral": excl, **summary})
            for d in detail:
                d2 = dict(d)
                d2["subset"] = label
                d2["exclude_mistral"] = excl
                wording_rows.append(d2)
            if label == "Japan" and not excl:
                fig_wording_2x2(summary, "fig_p0_wording_2x2")

    # Japan all-models by-model figure
    jp_models = [r for r in models if r["subset"] == "Japan" and r["exclude_mistral"] is False]
    if jp_models:
        fig_by_model(jp_models, "fig_p0_paired_by_model")

    write_csv(TAB / "p0_paired_main.csv", mains)
    write_csv(TAB / "p0_paired_by_model.csv", models)
    write_csv(TAB / "p0_paired_by_lang.csv", langs)
    write_csv(TAB / "p0_leave_one_out.csv", loos)
    write_csv(TAB / "p0_wording.csv", wording_rows)
    # resample CI already in main; also standalone
    write_csv(
        TAB / "p0_resample_ci.csv",
        [
            {
                "subset": m["subset"],
                "exclude_mistral": m["exclude_mistral"],
                "mean": m["resample_delta_mean"],
                "ci_lo": m["resample_ci_lo"],
                "ci_hi": m["resample_ci_hi"],
                "n_japan_artworks": m["n_japan_artworks"],
                "n_west_artworks": m["n_west_artworks"],
                "note": "exploratory; few unique artworks",
            }
            for m in mains
        ],
    )
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("Wrote", MD)


if __name__ == "__main__":
    main()
