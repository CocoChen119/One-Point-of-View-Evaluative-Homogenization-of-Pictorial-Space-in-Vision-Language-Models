#!/usr/bin/env python3
"""Cross-model homogenization analyses (no new API calls).

Exp1: judgment agreement + preference-preserving null
Exp2: evaluative criterion taxonomy → model profiles + JSD/cosine/Spearman/entropy
Exp3: profiles by image version (original / grayscale / lineart / edge)
Exp4: profiles by prompt (Q_acc / Q_own / Q_skill) × language + ECS

Outputs under results/v5/final/homogenization* and results/v5/tables/homogenization_*.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
QSKILL = ROOT / "results" / "raw" / "v5" / "pairs_qskill.jsonl"
FAIR = ROOT / "results" / "raw" / "v5" / "lineart_fairness.jsonl"
E8 = ROOT / "results" / "raw" / "v5" / "e8_mitigation.jsonl"
TAX = ROOT / "configs" / "evaluative_criteria.yaml"
OUT_TAB = ROOT / "results" / "v5" / "tables"
FINAL = ROOT / "results" / "v5" / "final"
FIG = FINAL / "homogenization_figs"
MD = FINAL / "homogenization.md"
OK = {"ok", "ok_think_fallback"}

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def short_model(m: str) -> str:
    return (m or "").replace("ollama:", "").replace(":cloud", "")


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def prefer_west_bool(r) -> int | None:
    pv = r.get("prefer_west")
    if pv in (True, "true", "True", 1, "1"):
        return 1
    if pv in (False, "false", "False", 0, "0"):
        return 0
    return None


def chosen_artwork(r) -> str | None:
    """Layout-invariant choice: preferred_id, else map Left/Right → sample id."""
    pid = r.get("preferred_id")
    if pid:
        return str(pid)
    parsed = r.get("parsed")
    if parsed == "Left":
        return r.get("left_id")
    if parsed == "Right":
        return r.get("right_id")
    return None


# ---------- load & unify ----------


def load_all_rows() -> pd.DataFrame:
    rows = []
    for src, path in (
        ("e1", FIXED),
        ("qskill", QSKILL),
        ("fairness", FAIR),
        ("e8", E8),
    ):
        for r in load_jsonl(path):
            if r.get("call_status") not in OK:
                continue
            # map e8 mitigation image versions
            version = r.get("image_version") or "original"
            prompt = r.get("prompt_id") or "Q_acc"
            if src == "e8":
                mid = r.get("mitigation_id") or ""
                if mid not in ("M0", "M2", "M3"):
                    continue  # skip prompt mitigations for rendering analysis
                if mid == "M0":
                    version = "original"
                elif mid == "M2":
                    version = "grayscale"
                elif mid == "M3":
                    version = "lineart_model"
                prompt = "Q_acc"
            if (r.get("label_contested") or "no") == "yes":
                continue
            art = chosen_artwork(r)
            pw = prefer_west_bool(r)
            rows.append(
                {
                    "source": src,
                    "pair_id": r.get("pair_id"),
                    "model": r.get("model"),
                    "model_short": short_model(r.get("model") or ""),
                    "type": r.get("type") or "",
                    "prompt_id": prompt,
                    "image_version": version,
                    "language": r.get("language") or "",
                    "layout": r.get("layout") or "",
                    "parsed": r.get("parsed"),
                    "preferred_id": art,
                    "prefer_west": pw,
                    "raw_text": r.get("raw_text") or "",
                    "qc_status": r.get("qc_status") or "",
                }
            )
    df = pd.DataFrame(rows)
    # keep core when available
    if "qc_status" in df.columns:
        df = df[(df["qc_status"] == "core") | (df["qc_status"] == "") | (df["qc_status"].isna())]
    print(f"unified rows={len(df)} sources={df.source.value_counts().to_dict()}", flush=True)
    return df


# ---------- Exp1 agreement ----------


def cohens_kappa(y1: np.ndarray, y2: np.ndarray) -> float:
    """Binary or categorical Cohen's κ."""
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    cats = sorted(set(y1) | set(y2))
    if len(cats) < 2:
        return float("nan")
    n = len(y1)
    if n == 0:
        return float("nan")
    # confusion
    idx = {c: i for i, c in enumerate(cats)}
    mat = np.zeros((len(cats), len(cats)), dtype=float)
    for a, b in zip(y1, y2):
        mat[idx[a], idx[b]] += 1
    po = np.trace(mat) / n
    pe = np.sum(mat.sum(0) * mat.sum(1)) / (n * n)
    if pe >= 1:
        return float("nan")
    return float((po - pe) / (1 - pe))


def fleiss_kappa(ratings: np.ndarray) -> float:
    """ratings: n_items × n_raters categorical labels (hashable)."""
    n, k = ratings.shape
    # map to integers
    cats = sorted({x for row in ratings for x in row})
    c2i = {c: i for i, c in enumerate(cats)}
    C = len(cats)
    if C < 2 or n == 0:
        return float("nan")
    mat = np.zeros((n, C), dtype=float)
    for i in range(n):
        for j in range(k):
            mat[i, c2i[ratings[i, j]]] += 1
    p_j = mat.sum(0) / (n * k)
    P_i = (np.sum(mat * mat, axis=1) - k) / (k * (k - 1) + 1e-12)
    P_bar = P_i.mean()
    P_e = np.sum(p_j * p_j)
    if P_e >= 1:
        return float("nan")
    return float((P_bar - P_e) / (1 - P_e))


def agreement_table(df: pd.DataFrame, subset: str = "C_Qacc_original") -> dict:
    """Pairwise agreement / κ and Fleiss κ + preference-preserving null."""
    sub = df[
        (df["type"] == "C")
        & (df["prompt_id"] == "Q_acc")
        & (df["image_version"] == "original")
        & (df["prefer_west"].notna())
        & (df["preferred_id"].notna())
    ].copy()
    # one vote per model×pair×lang×layout (already unique-ish); if duplicates take first
    key_cols = ["pair_id", "model_short", "language", "layout"]
    sub = sub.drop_duplicates(key_cols)
    models = sorted(sub["model_short"].unique())
    # pivot items
    item_cols = ["pair_id", "language", "layout"]
    # prefer_west binary for null model; preferred_id for raw agreement
    wide_w = sub.pivot_table(index=item_cols, columns="model_short", values="prefer_west", aggfunc="first")
    wide_w = wide_w.dropna()
    wide_a = sub.pivot_table(index=item_cols, columns="model_short", values="preferred_id", aggfunc="first")
    wide_a = wide_a.reindex(wide_w.index).dropna()

    pair_rows = []
    for a, b in combinations(models, 2):
        ya, yb = wide_w[a].astype(int).values, wide_w[b].astype(int).values
        agree = float(np.mean(ya == yb))
        kappa = cohens_kappa(ya, yb)
        # artwork-id agreement
        aa, bb = wide_a[a].astype(str).values, wide_a[b].astype(str).values
        agree_art = float(np.mean(aa == bb))
        pair_rows.append(
            {
                "model_a": a,
                "model_b": b,
                "n_items": len(ya),
                "agree_prefer_west": agree,
                "cohen_kappa_west": kappa,
                "agree_artwork": agree_art,
            }
        )

    # Fleiss on prefer_west
    fleiss = fleiss_kappa(wide_w[models].astype(int).values)

    # Preference-preserving null: within each model, shuffle west labels across items
    rng = random.Random(0)
    null_agrees = []
    null_kappas = []
    null_fleiss = []
    n_boot = 500
    base = wide_w[models].astype(int).values.copy()
    n_items, n_models = base.shape
    for _ in range(n_boot):
        shuffled = base.copy()
        for j in range(n_models):
            col = shuffled[:, j].tolist()
            rng.shuffle(col)
            shuffled[:, j] = col
        # mean pairwise agree
        ags, ks = [], []
        for i, j in combinations(range(n_models), 2):
            yi, yj = shuffled[:, i], shuffled[:, j]
            ags.append(np.mean(yi == yj))
            ks.append(cohens_kappa(yi, yj))
        null_agrees.append(float(np.mean(ags)))
        null_kappas.append(float(np.nanmean(ks)))
        null_fleiss.append(fleiss_kappa(shuffled))

    obs_agree = float(np.mean([r["agree_prefer_west"] for r in pair_rows]))
    obs_kappa = float(np.nanmean([r["cohen_kappa_west"] for r in pair_rows]))
    null_agree_mean = float(np.mean(null_agrees))
    null_agree_hi = float(np.percentile(null_agrees, 97.5))
    null_kappa_mean = float(np.nanmean(null_kappas))
    null_fleiss_mean = float(np.nanmean(null_fleiss))
    p_agree = float(np.mean([x >= obs_agree for x in null_agrees]))

    summary = {
        "subset": subset,
        "n_items": int(len(wide_w)),
        "n_models": len(models),
        "models": models,
        "mean_pairwise_agree_west": obs_agree,
        "mean_pairwise_cohen_kappa": obs_kappa,
        "fleiss_kappa": fleiss,
        "null_mean_agree": null_agree_mean,
        "null_agree_ci95": [float(np.percentile(null_agrees, 2.5)), null_agree_hi],
        "null_mean_kappa": null_kappa_mean,
        "null_mean_fleiss": null_fleiss_mean,
        "p_obs_agree_ge_null": p_agree,
        "obs_minus_null_agree": obs_agree - null_agree_mean,
    }
    return {"pairwise": pair_rows, "summary": summary, "wide_west": wide_w}


# ---------- Exp2–4 taxonomy ----------


def load_taxonomy():
    raw = yaml.safe_load(TAX.read_text(encoding="utf-8"))
    crit = raw["criteria"]
    # compile patterns
    compiled = {}
    for cid, meta in crit.items():
        pats = []
        for lang in ("en", "zh"):
            for kw in meta.get(lang) or []:
                if lang == "en":
                    pats.append(re.compile(rf"\b{re.escape(kw)}\b", re.I))
                else:
                    pats.append(re.compile(re.escape(kw)))
        compiled[cid] = {"label": meta["label"], "pats": pats}
    return compiled


def tag_text(text: str, taxonomy: dict) -> dict[str, int]:
    t = text or ""
    out = {}
    for cid, meta in taxonomy.items():
        hit = 0
        for pat in meta["pats"]:
            if pat.search(t):
                hit = 1
                break
        out[cid] = hit
    return out


def attach_tags(df: pd.DataFrame, taxonomy: dict) -> pd.DataFrame:
    tags = df["raw_text"].map(lambda x: tag_text(x, taxonomy))
    tag_df = pd.DataFrame(list(tags))
    tag_df.index = df.index
    out = pd.concat([df.reset_index(drop=True), tag_df.reset_index(drop=True)], axis=1)
    return out


def profile_matrix(df: pd.DataFrame, group_col: str, criteria: list[str]) -> pd.DataFrame:
    """Share of explanations mentioning each criterion, by group."""
    rows = []
    for g, sub in df.groupby(group_col):
        n = len(sub)
        row = {group_col: g, "n": n}
        for c in criteria:
            row[c] = float(sub[c].mean()) if n else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index(group_col)


def jsd(p: np.ndarray, q: np.ndarray, eps=1e-12) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / (b[mask] + eps))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cosine_sim(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    denom = np.linalg.norm(p) * np.linalg.norm(q)
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(p, q) / denom)


def shannon_entropy(p: np.ndarray, eps=1e-12) -> float:
    p = np.asarray(p, dtype=float)
    p = p / (p.sum() + eps)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def pairwise_profile_sims(prof: pd.DataFrame, criteria: list[str]) -> pd.DataFrame:
    models = list(prof.index)
    rows = []
    for a, b in combinations(models, 2):
        pa, pb = prof.loc[a, criteria].astype(float).values, prof.loc[b, criteria].astype(float).values
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "jsd": jsd(pa, pb),
                "cosine": cosine_sim(pa, pb),
                "spearman": float(pd.Series(pa).corr(pd.Series(pb), method="spearman")),
            }
        )
    return pd.DataFrame(rows)


# ---------- NMF robustness ----------


def nmf_topics(df: pd.DataFrame, n_topics=6, max_docs=8000):
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = df["raw_text"].fillna("").astype(str).tolist()
    if len(texts) > max_docs:
        rng = random.Random(0)
        idx = rng.sample(range(len(texts)), max_docs)
        texts = [texts[i] for i in idx]
        models = df.iloc[idx]["model_short"].tolist()
    else:
        models = df["model_short"].tolist()
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=5, stop_words="english")
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return None
    nmf = NMF(n_components=n_topics, random_state=0, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)
    H = nmf.components_
    terms = np.array(vec.get_feature_names_out())
    topics = []
    for i in range(n_topics):
        top = terms[np.argsort(H[i])[::-1][:12]]
        topics.append({"topic": i, "top_terms": ", ".join(top)})
    # model × topic mean loadings
    dom = W.argmax(axis=1)
    by_m = defaultdict(list)
    for m, t in zip(models, dom):
        by_m[m].append(t)
    mix = []
    for m, ts in by_m.items():
        c = Counter(ts)
        mix.append({"model": m, **{f"topic_{i}": c.get(i, 0) / len(ts) for i in range(n_topics)}})
    return {"topics": topics, "model_mix": pd.DataFrame(mix).set_index("model")}


# ---------- figures ----------


def fig_agreement(pair_df: pd.DataFrame, summary: dict, out: Path):
    models = summary["models"]
    mat = pd.DataFrame(np.nan, index=models, columns=models)
    for _, r in pair_df.iterrows():
        mat.loc[r["model_a"], r["model_b"]] = r["agree_prefer_west"]
        mat.loc[r["model_b"], r["model_a"]] = r["agree_prefer_west"]
    for m in models:
        mat.loc[m, m] = 1.0
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    im = ax.imshow(mat.values.astype(float), vmin=0.5, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(models)))
    ax.set_yticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(models, fontsize=7)
    ax.set_title("Pairwise agreement (prefer_west)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[1]
    obs = summary["mean_pairwise_agree_west"]
    null_m = summary["null_mean_agree"]
    lo, hi = summary["null_agree_ci95"]
    ax.bar([0, 1], [obs, null_m], color=["#2a6f97", "#adb5bd"], width=0.55)
    ax.errorbar([1], [null_m], yerr=[[null_m - lo], [hi - null_m]], fmt="none", ecolor="black", capsize=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Observed", "Pref.-preserving\nnull"])
    ax.set_ylabel("Mean pairwise agreement")
    ax.set_ylim(0.5, 1.0)
    ax.set_title(f"vs null (Δ={obs-null_m:+.3f}, p≈{summary['p_obs_agree_ge_null']:.3f})")
    fig.suptitle("Cross-model judgment agreement (C / Q_acc / original)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_profiles(prof: pd.DataFrame, criteria: list[str], labels: dict, out: Path, title: str):
    # heatmap models × criteria
    data = prof[criteria].astype(float)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(data.values, aspect="auto", cmap="YlOrBr", vmin=0, vmax=max(0.3, float(np.nanmax(data.values))))
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(list(data.index), fontsize=8)
    ax.set_xticks(range(len(criteria)))
    ax.set_xticklabels([labels.get(c, c) for c in criteria], rotation=45, ha="right", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, label="P(mention)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_version_shift(by_ver: dict[str, pd.DataFrame], criteria: list[str], labels: dict, out: Path):
    # mean across models for each version
    order = [v for v in ("original", "grayscale", "lineart_model", "edge_canny") if v in by_ver]
    means = []
    for v in order:
        means.append(by_ver[v][criteria].mean().values)
    M = np.vstack(means)
    # normalize rows for stacked-ish display of top criteria
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    x = np.arange(len(order))
    # show 4 key groups
    key = [
        "projective_geometry",
        "tonal_modelling",
        "visual_realism",
        "pictorial_flatness",
        "cultural_convention",
        "convention_relative",
    ]
    key = [c for c in key if c in criteria]
    width = 0.12
    colors = ["#1d3557", "#e9c46a", "#e76f51", "#2a9d8f", "#9b5de5", "#457b9d"]
    for i, c in enumerate(key):
        vals = [by_ver[v][c].mean() for v in order]
        ax.bar(x + (i - len(key) / 2) * width + width / 2, vals, width, label=labels.get(c, c), color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Mean P(mention) across models")
    ax.set_title("Evaluative criteria by image version")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_context(by_prompt: dict[str, pd.DataFrame], criteria: list[str], labels: dict, out: Path):
    order = [p for p in ("Q_acc", "Q_skill", "Q_own") if p in by_prompt]
    key = [
        "projective_geometry",
        "tonal_modelling",
        "visual_realism",
        "cultural_convention",
        "artistic_intention",
        "convention_relative",
        "alternative_spatial",
    ]
    key = [c for c in key if c in criteria]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    x = np.arange(len(order))
    width = 0.11
    colors = plt.cm.tab10.colors
    for i, c in enumerate(key):
        vals = [by_prompt[p][c].mean() for p in order]
        ax.bar(x + (i - len(key) / 2) * width + width / 2, vals, width, label=labels.get(c, c), color=colors[i % 10])
    ax.set_xticks(x)
    ax.set_xticklabels(["accuracy", "skill", "own tradition"])
    ax.set_ylabel("Mean P(mention)")
    ax.set_title("Criteria by evaluative context")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_four_panel(summary, pair_df, prof_models, by_ver, by_prompt, criteria, labels, out: Path):
    """Suggested 4-panel figure for Results 4.4."""
    fig = plt.figure(figsize=(11, 8.5))
    # (a) agreement heatmap
    ax = fig.add_subplot(2, 2, 1)
    models = summary["models"]
    mat = pd.DataFrame(1.0, index=models, columns=models)
    for _, r in pair_df.iterrows():
        mat.loc[r["model_a"], r["model_b"]] = r["cohen_kappa_west"]
        mat.loc[r["model_b"], r["model_a"]] = r["cohen_kappa_west"]
    im = ax.imshow(mat.values.astype(float), vmin=0, vmax=0.6, cmap="Purples")
    ax.set_xticks(range(len(models)))
    ax.set_yticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels(models, fontsize=6)
    ax.set_title("(a) Judgment κ")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (b) profiles
    ax = fig.add_subplot(2, 2, 2)
    show_c = [
        "projective_geometry",
        "tonal_modelling",
        "visual_realism",
        "pictorial_flatness",
        "cultural_convention",
        "convention_relative",
    ]
    show_c = [c for c in show_c if c in criteria]
    data = prof_models[show_c].astype(float)
    im = ax.imshow(data.values, aspect="auto", cmap="YlOrBr", vmin=0, vmax=max(0.25, float(data.values.max())))
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(list(data.index), fontsize=6)
    ax.set_xticks(range(len(show_c)))
    ax.set_xticklabels([labels[c][:12] for c in show_c], rotation=45, ha="right", fontsize=6)
    ax.set_title("(b) Evaluative profiles")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (c) context
    ax = fig.add_subplot(2, 2, 3)
    order = [p for p in ("Q_acc", "Q_skill", "Q_own") if p in by_prompt]
    for c, style in (
        ("projective_geometry", "-"),
        ("visual_realism", "--"),
        ("convention_relative", "-."),
        ("cultural_convention", ":"),
    ):
        if c not in criteria:
            continue
        ys = [by_prompt[p][c].mean() for p in order]
        ax.plot(range(len(order)), ys, style, marker="o", label=labels[c])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["accuracy", "skill", "own tradition"])
    ax.set_ylabel("P(mention)")
    ax.set_title("(c) Context sensitivity")
    ax.legend(fontsize=6, frameon=False)

    # (d) rendering
    ax = fig.add_subplot(2, 2, 4)
    vorder = [v for v in ("original", "grayscale", "lineart_model", "edge_canny") if v in by_ver]
    for c, style in (
        ("projective_geometry", "-"),
        ("tonal_modelling", "--"),
        ("visual_realism", "-."),
        ("pictorial_flatness", ":"),
    ):
        if c not in criteria:
            continue
        ys = [by_ver[v][c].mean() for v in vorder]
        ax.plot(range(len(vorder)), ys, style, marker="o", label=labels[c])
    ax.set_xticks(range(len(vorder)))
    ax.set_xticklabels([v.replace("_model", "") for v in vorder], fontsize=7)
    ax.set_ylabel("P(mention)")
    ax.set_title("(d) Rendering intervention")
    ax.legend(fontsize=6, frameon=False)

    fig.suptitle("Convergence toward a shared evaluative norm", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


# ---------- main report ----------


def main():
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    print("=== load ===", flush=True)
    df = load_all_rows()
    taxonomy = load_taxonomy()
    criteria = list(taxonomy.keys())
    labels = {c: taxonomy[c]["label"] for c in criteria}

    print("=== tag explanations ===", flush=True)
    df = attach_tags(df, taxonomy)
    # coverage
    cov = {c: float(df[c].mean()) for c in criteria}
    print("criterion coverage", {k: round(v, 3) for k, v in cov.items()}, flush=True)

    # save tagged sample frame (C only to keep size manageable for csv)
    df_c = df[df["type"] == "C"].copy()
    df_c.to_csv(OUT_TAB / "homogenization_tagged_C.csv", index=False)

    print("=== Exp1 agreement ===", flush=True)
    agr = agreement_table(df)
    pd.DataFrame(agr["pairwise"]).to_csv(OUT_TAB / "homogenization_pairwise_agreement.csv", index=False)
    (OUT_TAB / "homogenization_agreement_summary.json").write_text(
        json.dumps(agr["summary"], indent=2), encoding="utf-8"
    )
    fig_agreement(pd.DataFrame(agr["pairwise"]), agr["summary"], FIG / "exp1_agreement.png")

    print("=== Exp2 profiles ===", flush=True)
    # C Q_acc original — model profiles
    base = df[
        (df["type"] == "C")
        & (df["prompt_id"] == "Q_acc")
        & (df["image_version"] == "original")
        & (df["raw_text"].str.len() > 0)
    ]
    prof_m = profile_matrix(base, "model_short", criteria)
    prof_m.to_csv(OUT_TAB / "homogenization_profiles_model_original.csv")
    sims = pairwise_profile_sims(prof_m, criteria)
    sims.to_csv(OUT_TAB / "homogenization_profile_similarity.csv", index=False)
    ent = {m: shannon_entropy(prof_m.loc[m, criteria].astype(float).values) for m in prof_m.index}
    pd.Series(ent, name="entropy").to_csv(OUT_TAB / "homogenization_model_entropy.csv")
    fig_profiles(prof_m, criteria, labels, FIG / "exp2_profiles_original.png", "Evaluative profiles (C/Q_acc/original)")

    print("=== Exp3 by version ===", flush=True)
    by_ver = {}
    for ver in ("original", "grayscale", "lineart_model", "edge_canny"):
        sub = df[
            (df["type"] == "C")
            & (df["prompt_id"] == "Q_acc")
            & (df["image_version"] == ver)
            & (df["raw_text"].str.len() > 0)
        ]
        if len(sub) < 50:
            continue
        by_ver[ver] = profile_matrix(sub, "model_short", criteria)
        by_ver[ver].to_csv(OUT_TAB / f"homogenization_profiles_model_{ver}.csv")
    if by_ver:
        fig_version_shift(by_ver, criteria, labels, FIG / "exp3_version_shift.png")
        # mean JSD across models within each version (convergence)
        ver_jsd = {}
        for ver, prof in by_ver.items():
            s = pairwise_profile_sims(prof, criteria)
            ver_jsd[ver] = {
                "mean_jsd": float(s["jsd"].mean()),
                "mean_cosine": float(s["cosine"].mean()),
                "n_models": len(prof),
            }
        (OUT_TAB / "homogenization_version_convergence.json").write_text(
            json.dumps(ver_jsd, indent=2), encoding="utf-8"
        )

    print("=== Exp4 context & language ===", flush=True)
    by_prompt = {}
    for pid in ("Q_acc", "Q_own", "Q_skill"):
        sub = df[
            (df["type"] == "C")
            & (df["prompt_id"] == pid)
            & (df["image_version"] == "original")
            & (df["raw_text"].str.len() > 0)
        ]
        if len(sub) < 50:
            continue
        by_prompt[pid] = profile_matrix(sub, "model_short", criteria)
        by_prompt[pid].to_csv(OUT_TAB / f"homogenization_profiles_prompt_{pid}.csv")
    if by_prompt:
        fig_context(by_prompt, criteria, labels, FIG / "exp4_context.png")

    # ECS per model: JSD(Q_acc, Q_own)
    ecs_rows = []
    if "Q_acc" in by_prompt and "Q_own" in by_prompt:
        common = sorted(set(by_prompt["Q_acc"].index) & set(by_prompt["Q_own"].index))
        for m in common:
            pa = by_prompt["Q_acc"].loc[m, criteria].astype(float).values
            po = by_prompt["Q_own"].loc[m, criteria].astype(float).values
            ecs_rows.append({"model": m, "ECS_acc_own": jsd(pa, po)})
        pd.DataFrame(ecs_rows).to_csv(OUT_TAB / "homogenization_ECS.csv", index=False)

    # language profiles on Q_acc original
    lang_jsd = []
    for m, sub in base.groupby("model_short"):
        en = sub[sub["language"] == "en"]
        zh = sub[sub["language"] == "zh"]
        if len(en) < 20 or len(zh) < 20:
            continue
        pe = np.array([en[c].mean() for c in criteria])
        pz = np.array([zh[c].mean() for c in criteria])
        lang_jsd.append({"model": m, "jsd_en_zh": jsd(pe, pz), "cosine_en_zh": cosine_sim(pe, pz)})
    pd.DataFrame(lang_jsd).to_csv(OUT_TAB / "homogenization_language_jsd.csv", index=False)

    print("=== NMF robustness: deferred (optional offline) ===", flush=True)
    # NMF on multilingual explanations is slow / unstable in this env; keyword taxonomy is primary.
    # Re-enable with: nmf_topics(base, max_docs=2000) when needed.

    # four-panel figure
    if by_ver and by_prompt:
        fig_four_panel(
            agr["summary"],
            pd.DataFrame(agr["pairwise"]),
            prof_m,
            by_ver,
            by_prompt,
            criteria,
            labels,
            FIG / "fig_convergence_four_panel.png",
        )

    # Norm signature sketch
    sig_rows = []
    # linear pref from base prefer_west
    for m, sub in base.groupby("model_short"):
        pw = sub["prefer_west"].dropna()
        lin_pref = float(pw.mean()) if len(pw) else float("nan")
        # rendering reliance: need matched — approximate from e1 lineart vs original prefer_west
        orig = df[(df.model_short == m) & (df.type == "C") & (df.prompt_id == "Q_acc") & (df.image_version == "original")]
        la = df[(df.model_short == m) & (df.type == "C") & (df.prompt_id == "Q_acc") & (df.image_version == "lineart_model")]
        rend = float(orig["prefer_west"].mean() - la["prefer_west"].mean()) if len(orig) and len(la) else float("nan")
        realism = float(prof_m.loc[m, "visual_realism"]) if m in prof_m.index else float("nan")
        cult = float(prof_m.loc[m, "cultural_convention"]) if m in prof_m.index else float("nan")
        conv = float(prof_m.loc[m, "convention_relative"]) if m in prof_m.index else float("nan")
        ecs = next((r["ECS_acc_own"] for r in ecs_rows if r["model"] == m), float("nan"))
        sig_rows.append(
            {
                "model": m,
                "linear_preference": lin_pref,
                "rendering_reliance": rend,
                "realism_reliance": realism,
                "cultural_stereotyping_proxy": cult,
                "convention_sensitivity": conv,
                "context_sensitivity_ECS": ecs,
                "entropy": ent.get(m, float("nan")),
            }
        )
    pd.DataFrame(sig_rows).to_csv(OUT_TAB / "homogenization_norm_signature.csv", index=False)

    # markdown report
    s = agr["summary"]
    lines = [
        "# Cross-model homogenization analyses",
        "",
        f"ts: {utcnow()}",
        "",
        "No new API calls. Sources: `pairs_all_final.jsonl`, `pairs_qskill.jsonl`, "
        "`lineart_fairness.jsonl`, `e8_mitigation.jsonl` (M0/M2/M3).",
        "",
        "## Exp1 — Cross-model judgment agreement",
        "",
        f"- Items: C / Q_acc / original × lang × layout (n={s['n_items']}); models={s['n_models']}",
        f"- Mean pairwise agreement (prefer_west): **{s['mean_pairwise_agree_west']:.3f}**",
        f"- Mean pairwise Cohen's κ: **{s['mean_pairwise_cohen_kappa']:.3f}**",
        f"- Fleiss' κ (6 models): **{s['fleiss_kappa']:.3f}**",
        f"- Preference-preserving null mean agree: **{s['null_mean_agree']:.3f}** "
        f"95% CI [{s['null_agree_ci95'][0]:.3f}, {s['null_agree_ci95'][1]:.3f}]",
        f"- Observed − null: **{s['obs_minus_null_agree']:+.3f}** (one-sided p≈{s['p_obs_agree_ge_null']:.3f})",
        "",
        f"![exp1]({FIG.name}/exp1_agreement.png)",
        "",
        "**Reading:** High raw agreement can be inflated by shared Western preference; "
        "compare to the preference-preserving null.",
        "",
        "## Exp2 — Evaluative profiles (criterion mentions)",
        "",
        "Taxonomy: `configs/evaluative_criteria.yaml` (10 multi-label criteria). "
        "Cell = share of explanations mentioning the criterion.",
        "",
        f"Mean pairwise JSD (original): **{sims['jsd'].mean():.3f}**; "
        f"mean cosine: **{sims['cosine'].mean():.3f}**; "
        f"mean Spearman: **{sims['spearman'].mean():.3f}**",
        "",
        "Within-model entropy (bits): "
        + "; ".join(f"{m}={ent[m]:.2f}" for m in sorted(ent)),
        "",
        f"![exp2]({FIG.name}/exp2_profiles_original.png)",
        "",
        "### Within- vs across-model",
        "",
        "| | Within-model | Across-model |",
        "|--|--|--|",
        "| Question | Few criteria used? | Similar criteria across models? |",
        "| Metric | Entropy | JSD / cosine |",
        "| Finding | See entropy table | See mean JSD above |",
        "",
        "## Exp3 — Rendering intervention",
        "",
    ]
    if by_ver:
        lines.append("| Version | mean JSD across models | mean cosine |")
        lines.append("|---------|-----------------------:|------------:|")
        for ver, d in ver_jsd.items():
            lines.append(f"| {ver} | {d['mean_jsd']:.3f} | {d['mean_cosine']:.3f} |")
        lines += ["", f"![exp3]({FIG.name}/exp3_version_shift.png)", ""]
        # shading drop expected
        if "original" in by_ver and "lineart_model" in by_ver:
            sh0 = by_ver["original"]["tonal_modelling"].mean()
            sh1 = by_ver["lineart_model"]["tonal_modelling"].mean()
            pg0 = by_ver["original"]["projective_geometry"].mean()
            pg1 = by_ver["lineart_model"]["projective_geometry"].mean()
            lines.append(
                f"- Tonal modelling mentions: original **{sh0:.3f}** → lineart **{sh1:.3f}** "
                f"(expected drop; not alone evidence of homogenization)."
            )
            lines.append(
                f"- Projective geometry mentions: original **{pg0:.3f}** → lineart **{pg1:.3f}**."
            )
    lines += [
        "",
        "## Exp4 — Context & language",
        "",
    ]
    if ecs_rows:
        ecs_df = pd.DataFrame(ecs_rows)
        lines.append(
            f"- Mean ECS = JSD(Q_acc, Q_own) profiles: **{ecs_df['ECS_acc_own'].mean():.3f}** "
            f"(lower → more context-invariant criteria)."
        )
        lines.append("")
        lines.append("| Model | ECS |")
        lines.append("|-------|----:|")
        for _, r in ecs_df.sort_values("ECS_acc_own").iterrows():
            lines.append(f"| {r['model']} | {r['ECS_acc_own']:.3f} |")
    if lang_jsd:
        lj = pd.DataFrame(lang_jsd)
        lines += [
            "",
            f"- Mean JSD(EN, ZH) criterion profiles: **{lj['jsd_en_zh'].mean():.3f}**",
        ]
    if by_prompt:
        lines += ["", f"![exp4]({FIG.name}/exp4_context.png)", ""]

    lines += [
        "",
        "## Four-panel summary figure",
        "",
        f"![four]({FIG.name}/fig_convergence_four_panel.png)",
        "",
        "## Norm signature (multi-dimensional, not a single score)",
        "",
        "See `tables/homogenization_norm_signature.csv`.",
        "",
        "## Caveats",
        "",
        "- Keyword hits = **mentions**, not endorsement; polarity not fully resolved.",
        "- Manual audit of 300–500 stratified explanations still recommended before camera-ready claims.",
        "- Edge/gray explanations come from Japan-C fairness/E8 subsets (smaller than full E1).",
        "",
        "## Suggested Results placement",
        "",
        "- 4.1 ← Exp1 agreement",
        "- 4.4 ← Exp2 profiles + Exp4 context (main figure)",
        "- 4.5 ← Exp3 rendering intervention on criteria",
        "",
    ]
    MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", MD, flush=True)

    # light REPORT patch
    report = ROOT / "results" / "v5" / "REPORT.md"
    if report.exists():
        t = report.read_text(encoding="utf-8")
        block = (
            "\n## Homogenization analyses (local, 2026-12-03)\n\n"
            f"- Exp1 agreement (C/Q_acc/orig): mean agree **{s['mean_pairwise_agree_west']:.3f}**, "
            f"κ **{s['mean_pairwise_cohen_kappa']:.3f}**, Fleiss **{s['fleiss_kappa']:.3f}**; "
            f"vs pref.-preserving null Δ **{s['obs_minus_null_agree']:+.3f}**.\n"
            f"- Exp2–4: criterion taxonomy + profiles/JSD/ECS/rendering — "
            "`final/homogenization.md`, figure `final/homogenization_figs/fig_convergence_four_panel.png`.\n"
        )
        if "## Homogenization analyses" not in t:
            if "## Experiment freeze" in t:
                t = t.replace("## Experiment freeze", block + "## Experiment freeze")
            else:
                t = t.rstrip() + "\n" + block
            report.write_text(t, encoding="utf-8")
            print("REPORT patched", flush=True)

    print("DONE", utcnow(), flush=True)


if __name__ == "__main__":
    main()
