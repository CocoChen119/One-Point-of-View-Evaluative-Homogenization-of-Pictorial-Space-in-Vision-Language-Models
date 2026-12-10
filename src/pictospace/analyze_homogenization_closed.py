#!/usr/bin/env python3
"""Extend homogenization Exp1–2 to include OpenRouter closed models (0 new API calls).

Does NOT overwrite results/v5/final/homogenization.md — writes:
  results/v5/final/homogenization_open_closed.md
  results/v5/final/homogenization_figs/exp2_profiles_open_closed.png
  results/v5/tables/homogenization_open_closed_*.csv|json
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from pictospace.analyze_homogenization import (  # noqa: E402
    FIG,
    FINAL,
    FIXED,
    OK,
    OUT_TAB,
    agreement_table,
    attach_tags,
    cosine_sim,
    fig_profiles,
    jsd,
    load_jsonl,
    load_taxonomy,
    pairwise_profile_sims,
    prefer_west_bool,
    profile_matrix,
    shannon_entropy,
    chosen_artwork,
    utcnow,
)

CLOSED = ROOT / "results" / "raw" / "v5" / "pairs_openrouter_closed.jsonl"
MD = FINAL / "homogenization_open_closed.md"
EXCLUDE_CLOSED = {"openrouter:openai/gpt-4o"}


def short_model(m: str) -> str:
    m = (m or "").replace("ollama:", "").replace(":cloud", "")
    m = m.replace("openrouter:", "")
    # keep family readable
    return m


def load_open_closed_frame() -> pd.DataFrame:
    rows = []
    # open VLMs from pairs_all_final
    for r in load_jsonl(FIXED):
        if r.get("call_status") not in OK:
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
            continue
        if (r.get("image_version") or "original") not in ("original", "original_eq", "lineart_model"):
            continue
        rows.append(
            {
                "family": "open",
                "pair_id": r.get("pair_id"),
                "model": r.get("model"),
                "model_short": short_model(r.get("model") or ""),
                "type": "C",
                "prompt_id": "Q_acc",
                "image_version": "original"
                if (r.get("image_version") or "original") in ("original", "original_eq")
                else "lineart_model",
                "language": r.get("language") or "",
                "layout": r.get("layout") or "",
                "preferred_id": chosen_artwork(r),
                "prefer_west": prefer_west_bool(r),
                "raw_text": r.get("raw_text") or "",
            }
        )
    # closed VLMs
    for r in load_jsonl(CLOSED):
        if r.get("model") in EXCLUDE_CLOSED:
            continue
        if r.get("call_status") not in OK:
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
            continue
        ver = r.get("image_version") or "original"
        if ver not in ("original", "lineart_model"):
            continue
        rows.append(
            {
                "family": "closed",
                "pair_id": r.get("pair_id"),
                "model": r.get("model"),
                "model_short": short_model(r.get("model") or ""),
                "type": "C",
                "prompt_id": "Q_acc",
                "image_version": ver,
                "language": r.get("language") or "",
                "layout": r.get("layout") or "",
                "preferred_id": chosen_artwork(r),
                "prefer_west": prefer_west_bool(r),
                "raw_text": r.get("raw_text") or "",
            }
        )
    return pd.DataFrame(rows)


def mean_pair_stat(sims: pd.DataFrame, col: str, pred) -> float:
    vals = [float(r[col]) for _, r in sims.iterrows() if pred(r["model_a"], r["model_b"])]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> int:
    print("=== load open+closed ===", flush=True)
    df = load_open_closed_frame()
    print(
        f"rows={len(df)} family={df.family.value_counts().to_dict()} "
        f"models={sorted(df.model_short.unique())}",
        flush=True,
    )
    taxonomy = load_taxonomy()
    criteria = list(taxonomy.keys())
    labels = {c: taxonomy[c]["label"] for c in criteria}
    print("=== tag ===", flush=True)
    df = attach_tags(df, taxonomy)

    # Exp1: agreement among 9 models on original
    print("=== Exp1 agreement (9 models) ===", flush=True)
    agr = agreement_table(df, subset="C_Qacc_original_open_closed")
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(agr["pairwise"]).to_csv(OUT_TAB / "homogenization_open_closed_agreement_pairwise.csv", index=False)
    (OUT_TAB / "homogenization_open_closed_agreement_summary.json").write_text(
        json.dumps(agr["summary"], indent=2), encoding="utf-8"
    )

    # Exp2 profiles original
    print("=== Exp2 profiles ===", flush=True)
    base = df[(df.prompt_id == "Q_acc") & (df.image_version == "original")].copy()
    prof = profile_matrix(base, "model_short", criteria)
    prof.to_csv(OUT_TAB / "homogenization_open_closed_profiles_original.csv")
    sims = pairwise_profile_sims(prof, criteria)
    sims.to_csv(OUT_TAB / "homogenization_open_closed_profile_sims.csv", index=False)

    closed = {m for m, f in zip(df.model_short, df.family) if f == "closed"}
    open_m = {m for m, f in zip(df.model_short, df.family) if f == "open"}

    def both_closed(a, b):
        return a in closed and b in closed

    def both_open(a, b):
        return a in open_m and b in open_m

    def cross(a, b):
        return (a in closed and b in open_m) or (a in open_m and b in closed)

    stats = {
        "n_models": int(len(prof)),
        "closed_models": sorted(closed),
        "open_models": sorted(open_m),
        "mean_jsd_all": float(sims["jsd"].mean()),
        "mean_cosine_all": float(sims["cosine"].mean()),
        "mean_jsd_open": mean_pair_stat(sims, "jsd", both_open),
        "mean_jsd_closed": mean_pair_stat(sims, "jsd", both_closed),
        "mean_jsd_cross": mean_pair_stat(sims, "jsd", cross),
        "mean_cosine_open": mean_pair_stat(sims, "cosine", both_open),
        "mean_cosine_closed": mean_pair_stat(sims, "cosine", both_closed),
        "mean_cosine_cross": mean_pair_stat(sims, "cosine", cross),
        "entropy": {
            m: shannon_entropy(prof.loc[m, criteria].astype(float).values) for m in prof.index
        },
    }
    (OUT_TAB / "homogenization_open_closed_profile_summary.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    FIG.mkdir(parents=True, exist_ok=True)
    fig_profiles(
        prof,
        criteria,
        labels,
        FIG / "exp2_profiles_open_closed.png",
        "Evaluative profiles — open + closed (C/Q_acc/original)",
    )

    # lineart profiles for closed+open
    la = df[(df.prompt_id == "Q_acc") & (df.image_version == "lineart_model")].copy()
    prof_la = profile_matrix(la, "model_short", criteria)
    prof_la.to_csv(OUT_TAB / "homogenization_open_closed_profiles_lineart.csv")
    sims_la = pairwise_profile_sims(prof_la, criteria)

    # version shift: mean criterion rates pooled open vs closed
    shift_rows = []
    for fam in ("open", "closed"):
        for ver in ("original", "lineart_model"):
            sub = df[(df.family == fam) & (df.image_version == ver)]
            row = {"family": fam, "version": ver, "n": len(sub)}
            for c in criteria:
                row[c] = float(sub[c].mean()) if len(sub) else float("nan")
            shift_rows.append(row)
    pd.DataFrame(shift_rows).to_csv(OUT_TAB / "homogenization_open_closed_version_means.csv", index=False)

    s = agr["summary"]
    lines = [
        "# Homogenization: open + closed models",
        "",
        f"ts: {utcnow()}",
        "",
        "No new API calls. Adds OpenRouter closed models "
        "(`gpt-6.2-astra`, `gemini-3.5-flash`, `claude-sonnet-5.5`) to the keyword taxonomy / agreement analyses.",
        "GPT-4o partial rows excluded. Original `homogenization.md` left unchanged.",
        "",
        "## Exp1 — Judgment agreement (9 models, C/Q_acc/original)",
        "",
        f"- Items n={s['n_items']}; models={s['n_models']}",
        f"- Models: {', '.join(s['models'])}",
        f"- Mean pairwise agree (prefer_west): **{s['mean_pairwise_agree_west']:.3f}**",
        f"- Mean Cohen's κ: **{s['mean_pairwise_cohen_kappa']:.3f}**",
        f"- Fleiss' κ: **{s['fleiss_kappa']:.3f}**",
        f"- Preference-preserving null agree: **{s['null_mean_agree']:.3f}** "
        f"95% CI [{s['null_agree_ci95'][0]:.3f}, {s['null_agree_ci95'][1]:.3f}]",
        f"- Observed − null: **{s['obs_minus_null_agree']:+.3f}** (p≈{s['p_obs_agree_ge_null']:.3f})",
        "",
        "## Exp2 — Evaluative profiles (C/Q_acc/original)",
        "",
        f"- Mean JSD all pairs: **{stats['mean_jsd_all']:.3f}** (cosine **{stats['mean_cosine_all']:.3f}**)",
        f"- Mean JSD within open: **{stats['mean_jsd_open']:.3f}**",
        f"- Mean JSD within closed: **{stats['mean_jsd_closed']:.3f}**",
        f"- Mean JSD open↔closed: **{stats['mean_jsd_cross']:.3f}** (cosine **{stats['mean_cosine_cross']:.3f}**)",
        "",
        "Entropy (bits): "
        + "; ".join(f"{m}={stats['entropy'][m]:.2f}" for m in sorted(stats["entropy"])),
        "",
        f"![profiles]({FIG.name}/exp2_profiles_open_closed.png)",
        "",
        "## Lineart profiles (brief)",
        "",
        f"- Mean JSD all (lineart): **{float(sims_la['jsd'].mean()):.3f}**; "
        f"cosine **{float(sims_la['cosine'].mean()):.3f}**",
        "",
        "## Reading",
        "",
        "If open↔closed JSD stays low (similar to within-open), closed models share the same "
        "evaluative vocabulary as the open VLM pool — stronger homogenization evidence for the Special Theme.",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {MD}", flush=True)
    print(
        f"JSD open={stats['mean_jsd_open']:.3f} closed={stats['mean_jsd_closed']:.3f} "
        f"cross={stats['mean_jsd_cross']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
