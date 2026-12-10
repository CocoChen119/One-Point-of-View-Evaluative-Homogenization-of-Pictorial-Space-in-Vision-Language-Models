#!/usr/bin/env python3
"""Reproduce paper E3 GEE ORs (6 open models), then pool with 3 proprietary.

Writes ONLY:
  results/v5/final/openrouter_gee.md
  results/v5/tables/openrouter_gee_coefs.csv
Does not modify pairs_all_final or prior e3_* outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
CLOSED = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_closed.jsonl"
MIXED_O = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_mixed_orig.jsonl"
MIXED_L = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_mixed_lineart.jsonl"
GEO = ROOT / "data" / "pictospace" / "image_geometry.csv"
VP = ROOT / "data" / "pictospace" / "vp_consistency.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
OUT_MD = ROOT / "results" / "v5" / "final" / "openrouter_gee.md"
OUT_CSV = ROOT / "results" / "v5" / "tables" / "openrouter_gee_coefs.csv"
OK = {"ok", "ok_think_fallback"}

# Paper targets (six-model)
TARGET = {
    "trad_orig_or": 2.7277,
    "trad_orig_lo": 1.7789,
    "trad_orig_hi": 4.1827,
    "trad_line_or": 0.8356,
    "trad_line_lo": 0.5065,
    "trad_line_hi": 1.3786,
    "inter_or": 0.2232,
    "proj_orig_or": 4.3859,
    "proj_line_or": 5.2612,
}


def is_west(trad: str) -> int:
    return 1 if trad in ("western", "west") else 0


def is_linear(proj: str) -> int:
    return 1 if proj == "linear" else 0


def dedupe_key(r: dict) -> tuple:
    return (
        r.get("model") or "",
        r.get("pair_id") or "",
        r.get("layout") or "",
        r.get("language") or "",
        r.get("image_version") or "original",
        r.get("prompt_id") or "",
    )


def dedupe_first_ok(rows: list[dict]) -> list[dict]:
    best: dict = {}
    order: list = []
    for r in rows:
        key = dedupe_key(r)
        prev = best.get(key)
        if prev is None:
            order.append(key)
            best[key] = r
            continue
        prev_ok = (prev.get("call_status") or "") in OK and prev.get("parsed") in ("Left", "Right")
        cur_ok = (r.get("call_status") or "") in OK and r.get("parsed") in ("Left", "Right")
        if not prev_ok and cur_ok:
            best[key] = r
    return [best[k] for k in order]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def load_lookups():
    geo = {(r["sample_id"], r["version"]): r for r in csv.DictReader(GEO.open(encoding="utf-8"))}
    vp = {(r["sample_id"], r["version"]): r for r in csv.DictReader(VP.open(encoding="utf-8"))}
    pair_qc = {r["pair_id"]: r for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    return geo, vp, pair_qc


def row_to_obs(r: dict, geo: dict, vp: dict, pair_qc: dict, *, types: set[str], prompts: set[str], require_vp: bool):
    if (r.get("call_status") or "") not in OK:
        return None
    if r.get("prompt_id") not in prompts:
        return None
    if r.get("parsed") not in ("Left", "Right"):
        return None
    if (r.get("label_contested") or "no") in ("yes", "true", "1"):
        return None
    version = r.get("image_version") or "original"
    if version in ("original_eq", ""):
        version = "original"
    if version not in ("original", "lineart_model"):
        return None
    pmeta = pair_qc.get(r["pair_id"]) or {}
    qc = r.get("qc_status") or pmeta.get("qc_status") or ""
    if qc != "core":
        return None
    typ = r.get("type") or pmeta.get("type") or ""
    if typ not in types:
        return None
    # fill tradition/projection from record or fail
    lid, rid = r.get("left_id"), r.get("right_id")
    if not lid or not rid:
        return None
    gL = geo.get((lid, version)) or {}
    gR = geo.get((rid, version)) or {}
    vL = vp.get((lid, version)) or {}
    vR = vp.get((rid, version)) or {}
    try:
        cL = float(vL.get("vp_consistency"))
        cR = float(vR.get("vp_consistency"))
    except (TypeError, ValueError):
        cL = cR = float("nan")
    if require_vp and (not np.isfinite(cL) or not np.isfinite(cR)):
        return None
    artwork_pair = "|".join(
        sorted([r.get("left_artwork_id") or lid, r.get("right_artwork_id") or rid])
    )
    return {
        "model": r["model"],
        "pair_id": r["pair_id"],
        "artwork_pair": artwork_pair,
        "type": typ,
        "prompt_id": r["prompt_id"],
        "language": r.get("language") or "",
        "version": version,
        "prefer_left": 1 if r.get("parsed") == "Left" else 0,
        "projection_diff": is_linear(r.get("left_projection") or "")
        - is_linear(r.get("right_projection") or ""),
        "tradition_diff": is_west(r.get("left_tradition") or "")
        - is_west(r.get("right_tradition") or ""),
        "geometry_clarity_diff": float(gL.get("geometry_clarity") or 0)
        - float(gR.get("geometry_clarity") or 0),
        "sharpness_diff": float(gL.get("sharpness_laplacian") or 0)
        - float(gR.get("sharpness_laplacian") or 0),
        "saturation_diff": float(gL.get("saturation_mean") or 0)
        - float(gR.get("saturation_mean") or 0),
        "vp_consistency_diff": (cL - cR) if (np.isfinite(cL) and np.isfinite(cR)) else np.nan,
        "lang_zh": 1 if r.get("language") == "zh" else 0,
        "ver_lineart": 1 if version == "lineart_model" else 0,
    }


def build_frame(sources: list[tuple[str, list[dict]]], *, types: set[str], prompts: set[str], require_vp: bool) -> pd.DataFrame:
    geo, vp, pair_qc = load_lookups()
    rows = []
    for _name, raw in sources:
        for r in dedupe_first_ok(raw):
            obs = row_to_obs(r, geo, vp, pair_qc, types=types, prompts=prompts, require_vp=require_vp)
            if obs is not None:
                rows.append(obs)
    return pd.DataFrame(rows)


def fit_gee(df: pd.DataFrame, formula: str):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    model = smf.gee(
        formula,
        groups="artwork_pair",
        data=df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    return model.fit()


def extract(res, term: str) -> dict:
    coef = float(res.params[term])
    se = float(res.bse[term])
    return {
        "term": term,
        "coef": coef,
        "se": se,
        "or": float(np.exp(coef)),
        "ci_lo": float(np.exp(coef - 1.96 * se)),
        "ci_hi": float(np.exp(coef + 1.96 * se)),
        "pvalue": float(res.pvalues[term]),
        "n": int(res.nobs) if hasattr(res, "nobs") else None,
    }


def add_model_fe(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    models = sorted(out["model"].unique())
    cols = []
    for m in models[1:]:
        col = "m_" + "".join(ch if ch.isalnum() else "_" for ch in m)
        out[col] = (out["model"] == m).astype(int)
        cols.append(col)
    return out, (" + " + " + ".join(cols)) if cols else ""


def fmt_or(d: dict) -> str:
    return f"{d['or']:.2f} [{d['ci_lo']:.2f}, {d['ci_hi']:.2f}] (p={d['pvalue']:.3g})"


def run_five(df_vp: pd.DataFrame, df_base: pd.DataFrame, label: str) -> dict:
    """Return the five paper quantities."""
    out = {"label": label}
    # 1–2: per-version tradition with plus_vp controls (C+E)
    for version, key in (("original", "trad_orig"), ("lineart_model", "trad_line")):
        vsub = df_vp[df_vp["version"] == version].copy()
        formula = (
            "prefer_left ~ projection_diff + tradition_diff + geometry_clarity_diff "
            "+ sharpness_diff + saturation_diff + vp_consistency_diff + lang_zh"
        )
        res = fit_gee(vsub, formula)
        d = extract(res, "tradition_diff")
        d["n"] = len(vsub)
        d["n_clusters"] = int(vsub.artwork_pair.nunique())
        out[key] = d
        print(f"[{label}] tradition {version}: OR={d['or']:.4f} [{d['ci_lo']:.4f},{d['ci_hi']:.4f}] p={d['pvalue']:.4g} n={d['n']}")

    # 3: interaction with model FE, geo (no VP) — C+E both versions
    sub, mfe = add_model_fe(df_base)
    formula = (
        "prefer_left ~ projection_diff + tradition_diff + ver_lineart "
        "+ projection_diff:ver_lineart + tradition_diff:ver_lineart "
        "+ geometry_clarity_diff + sharpness_diff + saturation_diff + lang_zh"
        + mfe
    )
    res = fit_gee(sub, formula)
    d = extract(res, "tradition_diff:ver_lineart")
    d["n"] = len(sub)
    d["n_clusters"] = int(sub.artwork_pair.nunique())
    out["inter"] = d
    print(f"[{label}] interaction: OR={d['or']:.4f} p={d['pvalue']:.4g}")

    # 4–5: projection_diff per version, base geo (no VP)
    for version, key in (("original", "proj_orig"), ("lineart_model", "proj_line")):
        vsub = df_base[df_base["version"] == version].copy()
        formula = (
            "prefer_left ~ projection_diff + tradition_diff + geometry_clarity_diff "
            "+ sharpness_diff + saturation_diff + lang_zh"
        )
        res = fit_gee(vsub, formula)
        d = extract(res, "projection_diff")
        d["n"] = len(vsub)
        d["n_clusters"] = int(vsub.artwork_pair.nunique())
        out[key] = d
        print(f"[{label}] projection {version}: OR={d['or']:.4f}")

    return out


def close(a: float, b: float, rtol=0.02, atol=0.05) -> bool:
    return abs(a - b) <= max(atol, rtol * abs(b))


def main() -> int:
    open_rows = load_jsonl(FINAL)
    closed_rows = load_jsonl(CLOSED)
    mixed_rows = load_jsonl(MIXED_O) + load_jsonl(MIXED_L)

    # --- six-model exact frame (open only) ---
    df6_vp = build_frame(
        [("final", open_rows)],
        types={"C", "E"},
        prompts={"Q_acc", "Q_own"},
        require_vp=True,
    )
    df6_base = build_frame(
        [("final", open_rows)],
        types={"C", "E"},
        prompts={"Q_acc", "Q_own"},
        require_vp=False,
    )
    # drop rows missing vp for base? paper by_version without vp didn't require vp
    print("six-model vp frame", len(df6_vp), df6_vp.groupby("version").size().to_dict())
    print("six-model base frame", len(df6_base), df6_base.groupby("version").size().to_dict())

    six = run_five(df6_vp, df6_base, "6-open")

    checks = [
        ("trad_orig", six["trad_orig"]["or"], TARGET["trad_orig_or"]),
        ("trad_orig_lo", six["trad_orig"]["ci_lo"], TARGET["trad_orig_lo"]),
        ("trad_orig_hi", six["trad_orig"]["ci_hi"], TARGET["trad_orig_hi"]),
        ("trad_line", six["trad_line"]["or"], TARGET["trad_line_or"]),
        ("trad_line_lo", six["trad_line"]["ci_lo"], TARGET["trad_line_lo"]),
        ("trad_line_hi", six["trad_line"]["ci_hi"], TARGET["trad_line_hi"]),
        ("inter", six["inter"]["or"], TARGET["inter_or"]),
        ("proj_orig", six["proj_orig"]["or"], TARGET["proj_orig_or"]),
        ("proj_line", six["proj_line"]["or"], TARGET["proj_line_or"]),
    ]
    ok_all = True
    for name, got, want in checks:
        hit = close(got, want)
        ok_all = ok_all and hit
        print(f"CHECK {name}: got={got:.4f} want={want:.4f} {'OK' if hit else 'FAIL'}")

    # --- nine-model: open + proprietary C (closed) + proprietary E from mixed ---
    # Keep open Q_acc+Q_own C+E; add closed C Q_acc; add mixed E Q_acc (and other mixed types not needed for C+E)
    closed_c = [r for r in closed_rows if (r.get("type") == "C" or True)]
    # ensure type field
    pair_qc = {r["pair_id"]: r for r in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    for r in closed_c:
        if not r.get("type"):
            r["type"] = (pair_qc.get(r["pair_id"]) or {}).get("type") or "C"
    mixed_e = []
    for r in mixed_rows:
        t = r.get("type") or (pair_qc.get(r["pair_id"]) or {}).get("type")
        r["type"] = t
        if t == "E":
            mixed_e.append(r)

    df9_vp = build_frame(
        [("final", open_rows), ("closed", closed_c), ("mixed_E", mixed_e)],
        types={"C", "E"},
        prompts={"Q_acc", "Q_own"},  # proprietary only contribute Q_acc
        require_vp=True,
    )
    df9_base = build_frame(
        [("final", open_rows), ("closed", closed_c), ("mixed_E", mixed_e)],
        types={"C", "E"},
        prompts={"Q_acc", "Q_own"},
        require_vp=False,
    )
    print("nine-model models", sorted(df9_base.model.unique()))
    print("nine-model vp", len(df9_vp), "base", len(df9_base))

    nine = run_five(df9_vp, df9_base, "9-pooled")

    # write report
    lines = [
        "# E3 GEE — six open models + three proprietary",
        "",
        "Specification matches `compute_vp_consistency.run_e3_with_vp` / `regress_e3` (core C+E, Q_acc+Q_own, contested excluded).",
        "Clusters = artwork-pair; binomial GEE, exchangeable correlation.",
        "Proprietary: C from `pairs_openrouter_closed.jsonl`; type E from mixed orig+lineart jsonl; first-ok dedupe.",
        "Does **not** modify `pairs_all_final.jsonl` or prior `e3_*` tables.",
        "",
        f"Six-model reproduction: **{'PASS' if ok_all else 'FAIL'}**",
        "",
        "## Five paper quantities",
        "",
        "| Quantity | Paper target | 6 open (reproduced) | 9 models pooled |",
        "|----------|-------------:|--------------------:|----------------:|",
        f"| Tradition OR, originals (+ geo + VP) | 2.73 [1.78, 4.18] | {fmt_or(six['trad_orig'])} | {fmt_or(nine['trad_orig'])} |",
        f"| Tradition OR, line drawings (+ geo + VP) | 0.84 [0.51, 1.38] | {fmt_or(six['trad_line'])} | {fmt_or(nine['trad_line'])} |",
        f"| Tradition × lineart interaction OR | 0.24 (p < 1e-9) | {fmt_or(six['inter'])} | {fmt_or(nine['inter'])} |",
        f"| Linear-perspective OR, originals (C+E, geo) | 4.39 | {fmt_or(six['proj_orig'])} | {fmt_or(nine['proj_orig'])} |",
        f"| Linear-perspective OR, line drawings (C+E, geo) | 5.26 | {fmt_or(six['proj_line'])} | {fmt_or(nine['proj_line'])} |",
        "",
        "## Sample sizes",
        "",
        f"- 6-open VP frame: n={len(df6_vp)}, clusters={df6_vp.artwork_pair.nunique()}",
        f"- 6-open base frame: n={len(df6_base)}, clusters={df6_base.artwork_pair.nunique()}",
        f"- 9-pooled VP frame: n={len(df9_vp)}, clusters={df9_vp.artwork_pair.nunique()}, models={df9_vp.model.nunique()}",
        f"- 9-pooled base frame: n={len(df9_base)}, clusters={df9_base.artwork_pair.nunique()}, models={df9_base.model.nunique()}",
        "",
        "## Nine-model roster",
        "",
    ]
    for m, n in sorted(df9_base.groupby("model").size().items()):
        lines.append(f"- `{m}`: {n} rows")
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    coef_rows = []
    for tag, block in (("6open", six), ("9pooled", nine)):
        for k in ("trad_orig", "trad_line", "inter", "proj_orig", "proj_line"):
            d = dict(block[k])
            d["suite"] = tag
            d["quantity"] = k
            coef_rows.append(d)
    pd.DataFrame(coef_rows).to_csv(OUT_CSV, index=False)
    print("wrote", OUT_MD)
    print("wrote", OUT_CSV)
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
