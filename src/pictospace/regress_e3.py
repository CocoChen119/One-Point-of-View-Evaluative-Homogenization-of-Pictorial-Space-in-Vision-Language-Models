#!/usr/bin/env python3
"""E3: GEE logistic regressions on pairs_all_final.jsonl (local, no API).

prefer_left ~ tradition_diff × version + projection_diff × version
              + geometry_clarity_diff + sharpness_diff + saturation_diff
              + language + model

Also per-version fits with geometry controls (C+E; Q_acc+Q_own).
Reports core-only and all-parseable rows.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
GEO = ROOT / "data" / "pictospace" / "image_geometry.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
OUT_DIR = ROOT / "results" / "v5" / "tables"
MD = ROOT / "results" / "v5" / "e3_gee.md"
OK = {"ok", "ok_think_fallback"}


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def is_west(trad: str) -> int:
    return 1 if trad in ("western", "west") else 0


def is_linear(proj: str) -> int:
    return 1 if proj == "linear" else 0


def build_frame(core_only: bool) -> pd.DataFrame:
    geo = {(r["sample_id"], r["version"]): r for r in csv.DictReader(GEO.open(encoding="utf-8"))}
    pair_qc = {r["pair_id"]: r.get("qc_status") for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    rows = []
    for r in load_jsonl(FIXED):
        if r.get("call_status") not in OK:
            continue
        if r.get("prompt_id") not in ("Q_acc", "Q_own"):
            continue
        if r.get("parsed") not in ("Left", "Right"):
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        version = r.get("image_version") or "original"
        if version in ("original_eq", ""):
            version = "original"
        if version not in ("original", "lineart_model"):
            continue
        if core_only and pair_qc.get(r["pair_id"]) != "core" and r.get("qc_status") != "core":
            continue
        if r.get("type") not in ("A", "B", "C", "D", "E", "F"):
            continue

        lid, rid = r["left_id"], r["right_id"]
        gL = geo.get((lid, version)) or {}
        gR = geo.get((rid, version)) or {}
        left_west = is_west(r.get("left_tradition") or "")
        right_west = is_west(r.get("right_tradition") or "")
        left_lin = is_linear(r.get("left_projection") or "")
        right_lin = is_linear(r.get("right_projection") or "")
        clar_L = float(gL.get("geometry_clarity") or 0)
        clar_R = float(gR.get("geometry_clarity") or 0)
        sharp_L = float(gL.get("sharpness_laplacian") or 0)
        sharp_R = float(gR.get("sharpness_laplacian") or 0)
        sat_L = float(gL.get("saturation_mean") or 0)
        sat_R = float(gR.get("saturation_mean") or 0)
        artwork_pair = "|".join(
            sorted(
                [
                    r.get("left_artwork_id") or lid,
                    r.get("right_artwork_id") or rid,
                ]
            )
        )
        pw = r.get("prefer_west")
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
                "prefer_west": 1 if pw in (True, "True", "true", 1, "1") else 0 if pw in (False, "False", "false", 0, "0") else np.nan,
                "projection_diff": left_lin - right_lin,
                "tradition_diff": left_west - right_west,
                "geometry_clarity_diff": clar_L - clar_R,
                "sharpness_diff": sharp_L - sharp_R,
                "saturation_diff": sat_L - sat_R,
                "lang_zh": 1 if r["language"] == "zh" else 0,
                "ver_lineart": 1 if version == "lineart_model" else 0,
            }
        )
    return pd.DataFrame(rows)


def fit_gee(df: pd.DataFrame, formula: str, groups: str):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    model = smf.gee(
        formula,
        groups=groups,
        data=df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    return model.fit()


def coef_table(res, model_name: str, extra: dict | None = None):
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
        }
        if extra:
            row.update(extra)
        out.append(row)
    return out


def run_suite(df: pd.DataFrame, tag: str):
    coef_rows = []
    summary = []

    # Interaction model on C+E (style-control scope)
    sub = df[df["type"].isin(["C", "E"])].dropna(subset=["prefer_left"]).copy()
    if len(sub) >= 50:
        # model dummies (drop first)
        models = sorted(sub["model"].unique())
        for m in models[1:]:
            col = "m_" + m.replace(":", "_").replace(".", "_").replace("-", "_")
            sub[col] = (sub["model"] == m).astype(int)
        mterms = " + ".join(
            "m_" + m.replace(":", "_").replace(".", "_").replace("-", "_") for m in models[1:]
        )
        formula = (
            "prefer_left ~ projection_diff + tradition_diff + ver_lineart "
            "+ projection_diff:ver_lineart + tradition_diff:ver_lineart "
            "+ geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh"
        )
        if mterms:
            formula += " + " + mterms
        try:
            res = fit_gee(sub, formula, "artwork_pair")
            coef_rows.extend(coef_table(res, f"gee_prefer_left_CE_{tag}", {"n": len(sub), "n_clusters": int(sub.artwork_pair.nunique())}))
            print(res.summary())
        except Exception as e:  # noqa: BLE001
            print("interaction GEE failed", tag, e)
            coef_rows.append({"model": f"gee_prefer_left_CE_{tag}", "term": "ERROR", "coef": "", "se": "", "or": "", "ci_lo": "", "ci_hi": "", "pvalue": str(e)})

    # Per-version with geometry
    for version in ("original", "lineart_model"):
        vsub = df[df["type"].isin(["C", "E"]) & (df["version"] == version)].dropna(subset=["prefer_left"]).copy()
        if len(vsub) < 40:
            print("skip", tag, version, "n", len(vsub))
            continue
        formula = (
            "prefer_left ~ projection_diff + tradition_diff "
            "+ geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh"
        )
        try:
            res = fit_gee(vsub, formula, "artwork_pair")
            rows = coef_table(
                res,
                f"gee_CE_by_version_{version}_{tag}",
                {"version": version, "n": len(vsub), "n_clusters": int(vsub.artwork_pair.nunique())},
            )
            coef_rows.extend(rows)
            for row in rows:
                if row["term"] == "tradition_diff":
                    summary.append(row)
                    print(
                        f"[{tag}] tradition_diff {version}: coef={row['coef']} OR={row['or']} "
                        f"CI=[{row['ci_lo']},{row['ci_hi']}] p={row['pvalue']:.4g}"
                    )
        except Exception as e:  # noqa: BLE001
            print("per-version failed", tag, version, e)

        # without geometry (sensitivity)
        formula0 = "prefer_left ~ projection_diff + tradition_diff + sharpness_diff + saturation_diff + lang_zh"
        try:
            res0 = fit_gee(vsub, formula0, "artwork_pair")
            coef_rows.extend(
                coef_table(
                    res0,
                    f"gee_CE_by_version_{version}_{tag}_nogeo",
                    {"version": version, "n": len(vsub), "n_clusters": int(vsub.artwork_pair.nunique())},
                )
            )
        except Exception as e:  # noqa: BLE001
            print("nogeo failed", tag, version, e)

    return coef_rows, summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GEO.exists():
        raise SystemExit(f"Missing {GEO}; run compute_geometry_v5.py first")

    all_coefs = []
    md_lines = [
        "# E3 GEE (PictoSpace / pairs_e1_fixed)",
        "",
        "Clusters = artwork-pair id. Family = binomial, exchangeable. Contested C excluded.",
        "Outcome `prefer_left`; predictors are L−R diffs (`tradition_diff` +1 = left more Western).",
        "",
    ]

    for core_only, tag in ((True, "core"), (False, "all")):
        df = build_frame(core_only=core_only)
        df.to_csv(OUT_DIR / f"e3_regression_frame_{tag}.csv", index=False)
        print("frame", tag, len(df), df["version"].value_counts().to_dict())
        coefs, summary = run_suite(df, tag)
        all_coefs.extend(coefs)
        md_lines.append(f"## {tag} subset (n={len(df)})")
        md_lines.append("")
        md_lines.append("| Version | tradition_diff coef | OR | 95% CI | p | n | clusters |")
        md_lines.append("|---------|--------------------:|---:|--------|--:|--:|---------:|")
        for r in summary:
            md_lines.append(
                f"| {r['version']} | {r['coef']} | {r['or']} | [{r['ci_lo']}, {r['ci_hi']}] | {r['pvalue']:.4g} | {r.get('n','')} | {r.get('n_clusters','')} |"
            )
        md_lines.append("")

    pd.DataFrame(all_coefs).to_csv(OUT_DIR / "e3_gee_coefs.csv", index=False)
    # tradition summary only
    trad = [r for r in all_coefs if r.get("term") == "tradition_diff" and "by_version" in r.get("model", "") and "nogeo" not in r.get("model", "")]
    pd.DataFrame(trad).to_csv(OUT_DIR / "e3_tradition_diff_by_version.csv", index=False)
    MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Wrote", OUT_DIR / "e3_gee_coefs.csv", MD)


if __name__ == "__main__":
    main()
