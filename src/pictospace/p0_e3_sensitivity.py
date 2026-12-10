#!/usr/bin/env python3
"""P0.3: E3 geometry-control sensitivity on complete-feature pairs only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
GEO = ROOT / "data" / "pictospace" / "image_geometry.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
TAB = ROOT / "results" / "v5" / "tables"
FIG = ROOT / "results" / "v5" / "figures"
MD = ROOT / "results" / "v5" / "p0_e3_sensitivity.md"
OK = {"ok", "ok_think_fallback"}


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def is_west(t):
    return 1 if t in ("western", "west") else 0


def is_linear(p):
    return 1 if p == "linear" else 0


def finite(x):
    try:
        v = float(x)
        return v == v
    except Exception:
        return False


def build_frame(prompts=("Q_acc", "Q_own"), require_complete_geo=True):
    geo = {(r["sample_id"], r["version"]): r for r in csv.DictReader(GEO.open(encoding="utf-8"))}
    pair_qc = {r["pair_id"]: r.get("qc_status") for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    miss = {"no_geo_row": 0, "incomplete_feat": 0, "ok": 0}
    rows = []
    for r in load_jsonl(FIXED):
        if r.get("call_status") not in OK:
            continue
        if r.get("prompt_id") not in prompts:
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if pair_qc.get(r["pair_id"]) != "core" and r.get("qc_status") != "core":
            continue
        if r.get("type") not in ("C", "E"):
            continue
        version = r.get("image_version") or "original"
        if version in ("original_eq", ""):
            version = "original"
        if version not in ("original", "lineart_model"):
            continue
        lid, rid = r["left_id"], r["right_id"]
        gL, gR = geo.get((lid, version)), geo.get((rid, version))
        if not gL or not gR:
            miss["no_geo_row"] += 1
            if require_complete_geo:
                continue
            gL, gR = gL or {}, gR or {}
        feats = [
            gL.get("geometry_clarity"),
            gR.get("geometry_clarity"),
            gL.get("sharpness_laplacian"),
            gR.get("sharpness_laplacian"),
            gL.get("saturation_mean"),
            gR.get("saturation_mean"),
        ]
        if require_complete_geo and not all(finite(x) for x in feats):
            miss["incomplete_feat"] += 1
            continue
        miss["ok"] += 1
        clar_L = float(gL.get("geometry_clarity") or 0)
        clar_R = float(gR.get("geometry_clarity") or 0)
        sharp_L = float(gL.get("sharpness_laplacian") or 0)
        sharp_R = float(gR.get("sharpness_laplacian") or 0)
        sat_L = float(gL.get("saturation_mean") or 0)
        sat_R = float(gR.get("saturation_mean") or 0)
        artwork_pair = "|".join(sorted([r.get("left_artwork_id") or lid, r.get("right_artwork_id") or rid]))
        rows.append(
            {
                "model": r["model"],
                "pair_id": r["pair_id"],
                "artwork_pair": artwork_pair,
                "type": r["type"],
                "prompt_id": r["prompt_id"],
                "language": r["language"],
                "version": version,
                "prefer_left": 1 if r.get("parsed") == "Left" else 0,
                "prefer_west": 1 if r.get("prefer_west") in (True, "True", "true", 1, "1") else 0,
                "projection_diff": is_linear(r.get("left_projection")) - is_linear(r.get("right_projection")),
                "tradition_diff": is_west(r.get("left_tradition")) - is_west(r.get("right_tradition")),
                "geometry_clarity_diff": clar_L - clar_R,
                "sharpness_diff": sharp_L - sharp_R,
                "saturation_diff": sat_L - sat_R,
                "lang_zh": 1 if r["language"] == "zh" else 0,
                "ver_lineart": 1 if version == "lineart_model" else 0,
                "left_id": lid,
                "right_id": rid,
            }
        )
    return pd.DataFrame(rows), miss


def fit_gee(df, formula, groups="artwork_pair"):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    model = smf.gee(formula, groups=groups, data=df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    return model.fit()


def coef_row(res, model_name, extra=None):
    out = []
    for name, val, se in zip(res.params.index, res.params.values, res.bse.values):
        row = {
            "model": model_name,
            "term": name,
            "coef": round(float(val), 4),
            "se": round(float(se), 4),
            "or": round(float(np.exp(val)), 4),
            "ci_lo": round(float(np.exp(val - 1.96 * se)), 4),
            "ci_hi": round(float(np.exp(val + 1.96 * se)), 4),
            "pvalue": float(res.pvalues[name]),
            "n": extra.get("n") if extra else "",
            "n_clusters": extra.get("n_clusters") if extra else "",
        }
        if extra:
            for k, v in extra.items():
                if k not in row:
                    row[k] = v
        out.append(row)
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    lines = ["# P0.3 E3 geometry-control sensitivity", ""]

    # Missingness audit (zero-imputation risk)
    df_all, miss_all = build_frame(require_complete_geo=False)
    df_ok, miss_ok = build_frame(require_complete_geo=True)
    lines += [
        "## Feature completeness",
        f"- Rows with both geo rows present & finite clarity/sharp/sat (complete): **{miss_ok['ok']}**",
        f"- Dropped no_geo_row: {miss_ok['no_geo_row']}, incomplete_feat: {miss_ok['incomplete_feat']}",
        f"- If zeros allowed: would keep {miss_all['ok']} (includes zero-filled missing).",
        "",
    ]

    coef_rows = []
    # Same complete sample: with vs without geo; interaction model
    sub = df_ok.copy()
    lines.append(f"## Complete-feature sample n={len(sub)} clusters={sub.artwork_pair.nunique()}")
    formula_inter = (
        "prefer_left ~ projection_diff + tradition_diff + ver_lineart "
        "+ tradition_diff:ver_lineart + projection_diff:ver_lineart "
        "+ geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh"
    )
    formula_nogeo = (
        "prefer_left ~ projection_diff + tradition_diff + ver_lineart "
        "+ tradition_diff:ver_lineart + projection_diff:ver_lineart "
        "+ sharpness_diff + saturation_diff + lang_zh"
    )
    # Also drop sharp/sat for pure "no image controls"
    formula_bare = (
        "prefer_left ~ projection_diff + tradition_diff + ver_lineart "
        "+ tradition_diff:ver_lineart + projection_diff:ver_lineart + lang_zh"
    )

    for label, formula in (
        ("with_geo", formula_inter),
        ("no_geo_keep_sharp_sat", formula_nogeo),
        ("bare_no_image_feats", formula_bare),
    ):
        try:
            res = fit_gee(sub, formula)
            extra = {"n": len(sub), "n_clusters": int(sub.artwork_pair.nunique()), "prompts": "Q_acc+Q_own"}
            coef_rows.extend(coef_row(res, f"interaction_{label}", extra))
            # highlight interaction
            if "tradition_diff:ver_lineart" in res.params.index:
                i = list(res.params.index).index("tradition_diff:ver_lineart")
                lines.append(
                    f"- {label}: tradition×lineart coef={float(res.params.iloc[i]):.3f} "
                    f"OR={float(np.exp(res.params.iloc[i])):.3f} p={float(res.pvalues.iloc[i]):.4g}"
                )
        except Exception as e:  # noqa: BLE001
            lines.append(f"- {label} FAILED: {e}")

    # Q_acc only vs Q_acc+Q_own on complete
    for prompts, tag in ((("Q_acc",), "Q_acc_only"), (("Q_acc", "Q_own"), "Q_acc_Q_own")):
        dfp, _ = build_frame(prompts=prompts, require_complete_geo=True)
        try:
            res = fit_gee(dfp, formula_inter)
            coef_rows.extend(
                coef_row(res, f"interaction_with_geo_{tag}", {"n": len(dfp), "n_clusters": int(dfp.artwork_pair.nunique()), "prompts": tag})
            )
            term = "tradition_diff:ver_lineart"
            if term in res.params.index:
                lines.append(
                    f"- {tag}: tradition×lineart OR={float(np.exp(res.params[term])):.3f} p={float(res.pvalues[term]):.4g} n={len(dfp)}"
                )
        except Exception as e:  # noqa: BLE001
            lines.append(f"- {tag} FAILED: {e}")

    # Per-version with/without geo on complete
    lines.append("")
    lines.append("## Per-version tradition_diff (complete features)")
    lines.append("| Prompts | Version | with_geo OR | p | no_geo OR | p | n |")
    lines.append("|---------|---------|------------:|--:|----------:|--:|--:|")
    for prompts, tag in ((("Q_acc",), "Q_acc"), (("Q_acc", "Q_own"), "both")):
        dfp, _ = build_frame(prompts=prompts, require_complete_geo=True)
        for version in ("original", "lineart_model"):
            vsub = dfp[dfp.version == version].copy()
            if len(vsub) < 40:
                continue
            f_geo = "prefer_left ~ projection_diff + tradition_diff + geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh"
            f_ng = "prefer_left ~ projection_diff + tradition_diff + sharpness_diff + saturation_diff + lang_zh"
            try:
                r1 = fit_gee(vsub, f_geo)
                r0 = fit_gee(vsub, f_ng)
                coef_rows.extend(coef_row(r1, f"byver_{tag}_{version}_geo", {"version": version, "n": len(vsub), "n_clusters": int(vsub.artwork_pair.nunique())}))
                coef_rows.extend(coef_row(r0, f"byver_{tag}_{version}_nogeo", {"version": version, "n": len(vsub), "n_clusters": int(vsub.artwork_pair.nunique())}))
                lines.append(
                    f"| {tag} | {version} | {float(np.exp(r1.params['tradition_diff'])):.3f} | {float(r1.pvalues['tradition_diff']):.3g} | "
                    f"{float(np.exp(r0.params['tradition_diff'])):.3f} | {float(r0.pvalues['tradition_diff']):.3g} | {len(vsub)} |"
                )
            except Exception as e:  # noqa: BLE001
                lines.append(f"| {tag} | {version} | FAIL | | | | {e} |")

    # Scatter: geo clarity change vs flip magnitude for C Q_acc matched pairs
    c_rows = [r for r in load_jsonl(FIXED) if r.get("type") == "C" and r.get("prompt_id") == "Q_acc" and r.get("call_status") in OK and r.get("qc_status") == "core" and (r.get("label_contested") or "no") != "yes"]
    geo = {(r["sample_id"], r["version"]): r for r in csv.DictReader(GEO.open(encoding="utf-8"))}
    by = {}
    for r in c_rows:
        if r.get("parsed") not in ("Left", "Right"):
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        key = (r["model"], r["pair_id"], r["language"], r["layout"])
        by.setdefault(key, {})[v] = r
    xs, ys, pids = [], [], []
    for key, d in by.items():
        if "original" not in d or "lineart_model" not in d:
            continue
        o, l = d["original"], d["lineart_model"]
        # mean |clarity change| across two sides
        changes = []
        for sid in (o["left_id"], o["right_id"]):
            g0, g1 = geo.get((sid, "original")), geo.get((sid, "lineart_model"))
            if g0 and g1 and finite(g0.get("geometry_clarity")) and finite(g1.get("geometry_clarity")):
                changes.append(abs(float(g1["geometry_clarity"]) - float(g0["geometry_clarity"])))
        if not changes:
            continue
        ow = 1 if o.get("prefer_west") in (True, "True", "true", 1, "1") else 0
        lw = 1 if l.get("prefer_west") in (True, "True", "true", 1, "1") else 0
        xs.append(float(np.mean(changes)))
        ys.append(ow - lw)  # positive = dropped west preference
        pids.append(key[1])

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.scatter(xs, ys, s=12, alpha=0.35, c="#2f5d50")
    ax.axhline(0, color="#8a8680", lw=0.7, ls=(0, (2, 2)))
    ax.set_xlabel("|Δ geometry_clarity| (mean of two sides)")
    ax.set_ylabel("prefer_west orig − lineart (matched)")
    ax.set_title("P0.3 Geo change vs style flip (C/Q_acc)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(FIG / "fig_p0_geo_vs_flip.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_p0_geo_vs_flip.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    lines += ["", f"Scatter n_matched_conditions={len(xs)} → `figures/fig_p0_geo_vs_flip.png`", ""]

    pd.DataFrame(coef_rows).to_csv(TAB / "p0_e3_sensitivity_coefs.csv", index=False)
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Wrote", MD, TAB / "p0_e3_sensitivity_coefs.csv")


if __name__ == "__main__":
    main()
