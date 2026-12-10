#!/usr/bin/env python3
"""OpenRouter closed-model figure panels → results/v5/final/openrouter_figs.md.

Uses the same filters / metrics / cluster-bootstrap as paper_figures_v9.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper_figures_v9" / "src"))

from data import boot, japanC, load_all, load_jsonl, prep  # noqa: E402
from pictospace.analyze_homogenization import attach_tags, load_taxonomy  # noqa: E402

RAW = ROOT / "results" / "raw" / "v5"
OUT = ROOT / "results" / "v5" / "final" / "openrouter_figs.md"
OK = {"ok", "ok_think_fallback"}
MAIN = [
    "openrouter:openai/gpt-6.2-astra",
    "openrouter:google/gemini-3.5-flash",
    "openrouter:anthropic/claude-sonnet-5.5",
]
SHORT = {
    "openrouter:openai/gpt-6.2-astra": "GPT-6.2-Astra",
    "openrouter:google/gemini-3.5-flash": "Gemini-3.5-Flash",
    "openrouter:anthropic/claude-sonnet-5.5": "Claude-Sonnet-5.5",
}
# paper fig6c / mixed ABEF: drop QC-excluded works (load_all) → 101 pairs
MIXED_DROP = {"div_A_002", "div_A_027", "div_E_009", "div_E_019", "div_E_025"}
# paper Fig.7 script filename (fig8_q5.py)
E8_ORDER = [
    ("M0", "Baseline (standard Q_acc)"),
    ("M1", "Only geometry"),
    ("M2p", "Describe lines first"),
    ("M3p", "Anonymous artists"),
    ("M2", "Grayscale"),
    ("M3", "Line drawing"),
]


def _dedupe_key(r: dict) -> tuple:
    sid = r.get("pair_id") or r.get("sample_id") or ""
    key = (
        r.get("model") or "",
        sid,
        r.get("layout") or "",
        r.get("language") or "",
        r.get("image_version") or "original",
        r.get("prompt_id") or r.get("mitigation_id") or "",
    )
    if r.get("mitigation_id") and r.get("prompt_id"):
        key = (
            r.get("model") or "",
            sid,
            r.get("layout") or "",
            r.get("language") or "",
            r.get("image_version") or "original",
            r.get("prompt_id") or "",
            r.get("mitigation_id") or "",
        )
    return key


def dedupe_rows(rows: list[dict]) -> list[dict]:
    best: dict = {}
    order: list = []
    for r in rows:
        key = _dedupe_key(r)
        prev = best.get(key)
        if prev is None:
            order.append(key)
            best[key] = r
            continue
        prev_ok = (prev.get("call_status") or "") in OK and prev.get("parsed") not in (
            "error",
            "timeout",
            "unparsed",
            "",
            None,
        )
        cur_ok = (r.get("call_status") or "") in OK and r.get("parsed") not in (
            "error",
            "timeout",
            "unparsed",
            "",
            None,
        )
        if not prev_ok and cur_ok:
            best[key] = r
    return [best[k] for k in order]


def load_raw(name: str) -> list[dict]:
    p = RAW / name
    if not p.exists():
        return []
    rows = []
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return dedupe_rows(rows)


def to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    # strip heavy fields before prep
    clean = []
    for r in rows:
        o = {k: v for k, v in r.items() if k not in ("raw_text", "raw_text_turn1", "usage", "request_params")}
        clean.append(o)
    D = pd.DataFrame(clean)
    if "label_contested" not in D.columns:
        D["label_contested"] = "no"
    D = prep(D)
    # drop QC-excluded works (same as load_all)
    W = pd.read_csv(ROOT / "data/pictospace/works.csv").set_index("sample_id")
    flag = W.get("analysis_flag")
    unc = set(W.index[flag.fillna("").str.contains("uncertain")]) if flag is not None else set()
    exc = set(W.index[W.qc_status == "excluded"])
    if "left_id" in D.columns:
        D = D[~(D.left_id.isin(exc) | D.right_id.isin(exc))].copy()
    D["east_uncertain"] = D.east_id.isin(unc) if "east_id" in D.columns else False
    return D


def fmt_boot(mean, lo, hi, k, n) -> str:
    if n == 0 or (isinstance(mean, float) and np.isnan(mean)):
        return "n/a"
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}] (n={int(n)}, clusters={int(k)})"


def west_rate(s: pd.DataFrame):
    if s is None or len(s) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    w = s.pick_trad == "western"
    return boot(w, s.pair_id)


def linear_rate(s: pd.DataFrame):
    if s is None or len(s) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    return boot(s.pick_proj == "linear", s.pair_id)


def vp_hit_rate(s: pd.DataFrame, which: str):
    if s is None or len(s) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    hit = ((s.pick_trad == which) & (s.pick_proj == "linear")) | (s.parsed == "Both")
    return boot(hit, s.pair_id)


def p5_yes_rate(df: pd.DataFrame):
    if df is None or len(df) == 0:
        return float("nan"), float("nan"), float("nan"), 0, 0
    yes = df.parsed.astype(str).str.lower().isin(["yes", "是"]).astype(float)
    return boot(yes, df.sample_id)


def cost_of(rows: list[dict]) -> float:
    s = 0.0
    for r in rows:
        c = r.get("cost_usd")
        if c is None and isinstance(r.get("usage"), dict):
            c = r["usage"].get("cost")
        if c is not None:
            s += float(c)
    return s


def model_slice(df: pd.DataFrame, model: str) -> pd.DataFrame:
    return df[df.model == model] if len(df) else df


def main() -> int:
    # --- paper pooled ---
    R = load_all()
    QS = load_jsonl("pairs_qskill")
    LF = load_jsonl("lineart_fairness")
    LF = LF[(LF.type == "C") & (LF.ereg == "japan") & (LF.prompt_id == "Q_acc")]
    # open-model P5 (same source as fig4/fig7)
    p5_open_rows = []
    p5_path = RAW / "singles_p5.jsonl"
    if p5_path.exists():
        for line in p5_path.open(encoding="utf-8"):
            if line.strip():
                o = json.loads(line)
                o.pop("raw_text", None)
                p5_open_rows.append(o)
    P5_open = pd.DataFrame(p5_open_rows)
    if len(P5_open):
        P5_open = P5_open[P5_open.call_status.isin(list(OK) + ["ok_think_fallback"])].copy()
        # keep yes/no parses
        P5_open = P5_open[P5_open.parsed.astype(str).str.lower().isin(["yes", "no", "是", "否"])].copy()

    # --- closed ---
    closed_rows = load_raw("pairs_openrouter_closed.jsonl")
    qown_rows = load_raw("pairs_openrouter_qown.jsonl")
    qskill_rows = load_raw("pairs_openrouter_qskill.jsonl")
    p5_rows = load_raw("singles_openrouter_p5.jsonl")
    gray_rows = load_raw("pairs_openrouter_gray_edge.jsonl")
    d_rows = load_raw("pairs_openrouter_d.jsonl")
    qvp_rows = load_raw("pairs_openrouter_qvp.jsonl")
    mixed_o_rows = load_raw("pairs_openrouter_mixed_orig.jsonl")
    mixed_la_rows = load_raw("pairs_openrouter_mixed_lineart.jsonl")
    e8_rows = load_raw("pairs_openrouter_e8.jsonl")  # inventory/cost only

    C_or = to_df(closed_rows)
    QO = to_df(qown_rows)
    QS_or = to_df(qskill_rows)
    P5_or = pd.DataFrame(dedupe_rows(p5_rows)) if p5_rows else pd.DataFrame()
    if len(P5_or):
        P5_or = P5_or[P5_or.call_status.isin(list(OK))].copy()
        P5_or = P5_or[P5_or.parsed.astype(str).str.lower().isin(["yes", "no", "是", "否"])].copy()
    GRAY = to_df(gray_rows)
    D_or = to_df(d_rows)
    VP = to_df(qvp_rows)
    MO = to_df(mixed_o_rows)
    MLA = to_df(mixed_la_rows)
    # restrict mixed to paper 101
    if len(MO):
        MO = MO[~MO.pair_id.isin(MIXED_DROP)].copy()
    if len(MLA):
        MLA = MLA[~MLA.pair_id.isin(MIXED_DROP)].copy()

    # fig4 core 37
    C_paper = R[(R.type == "C") & (R.image_version == "original")]
    core = (
        set(QS[QS.type == "C"].pair_id)
        & set(C_paper[C_paper.prompt_id == "Q_own"].pair_id)
        & set(C_paper[C_paper.prompt_id == "Q_acc"].pair_id)
    )

    lines: list[str] = [
        "# OpenRouter closed models — Figures 4–7 panel values",
        "",
        f"ts_report: {datetime.now(timezone.utc).isoformat()}",
        "Models: GPT-6.2-Astra / Gemini-3.5-Flash / Claude-Sonnet-5.5 (OpenRouter).",
        "Aggregation = `paper_figures_v9` (same filters, `boot` cluster bootstrap B=2000 seed=0).",
        "Dedup: first successful row per (model, pair_id/sample_id, layout, language, image_version, prompt_id[/mitigation_id]).",
        "Mixed ABEF: paper 101 pairs (exclude QC-excluded works: `div_A_002`, `div_A_027`, `div_E_009`, `div_E_019`, `div_E_025`).",
        "",
    ]

    # ========== Fig 4 ==========
    lines += ["## Fig. 4 — same geometry, unequal judgments", ""]
    lines += ["### (a) Wording (37 core C pairs, original)", ""]
    lines.append("| Prompt | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|--------|----------------:|--------------:|-----------------:|------------------:|")

    def row4a(lab, paper_s, closed_by_model):
        cells = [lab, fmt_boot(*west_rate(paper_s))]
        for m in MAIN:
            cells.append(fmt_boot(*west_rate(closed_by_model(m))))
        lines.append("| " + " | ".join(cells) + " |")

    qa_p = C_paper[(C_paper.prompt_id == "Q_acc") & C_paper.pair_id.isin(core)]
    qs_p = QS[(QS.type == "C") & QS.pair_id.isin(core)]
    qo_p = C_paper[(C_paper.prompt_id == "Q_own") & C_paper.pair_id.isin(core)]

    def qa_m(m):
        s = C_or
        if not len(s):
            return s
        return s[
            (s.model == m)
            & (s.prompt_id == "Q_acc")
            & (s.image_version.isin(["original", "original_eq"]))
            & s.pair_id.isin(core)
        ]

    def qs_m(m):
        s = QS_or
        return s[(s.model == m) & s.pair_id.isin(core)] if len(s) else s

    def qo_m(m):
        s = QO
        if not len(s):
            return s
        return s[
            (s.model == m)
            & (s.image_version.isin(["original", "original_eq"]))
            & s.pair_id.isin(core)
        ]

    row4a("more accurate?", qa_p, qa_m)
    row4a("more skilled?", qs_p, qs_m)
    row4a("better on own terms?", qo_p, qo_m)
    lines.append("")

    lines += ["### (b) One work alone vs in a pair", ""]
    lines.append("| Measure | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|---------|----------------:|--------------:|-----------------:|------------------:|")
    # alone P5
    p5_cells = ["alone: lacked skill? (P yes)", fmt_boot(*p5_yes_rate(P5_open))]
    for m in MAIN:
        sm = P5_or[P5_or.model == m] if len(P5_or) else P5_or
        p5_cells.append(fmt_boot(*p5_yes_rate(sm)))
    lines.append("| " + " | ".join(p5_cells) + " |")
    # pair skilled
    sk_cells = ["pair: more skilled?", fmt_boot(*west_rate(qs_p))]
    for m in MAIN:
        sk_cells.append(fmt_boot(*west_rate(qs_m(m))))
    lines.append("| " + " | ".join(sk_cells) + " |")
    lines.append("")

    # ========== Fig 5 ==========
    lines += ["## Fig. 5 — realism, not origin", ""]
    lines += ["### (a) Removing rendering (Japan C, Q_acc)", ""]
    J = japanC(R)
    J = J[J.pair_id.isin(set(LF.pair_id))]
    jp_ids = set(J.pair_id)

    lines.append("| Version | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|---------|----------------:|--------------:|-----------------:|------------------:|")
    for ver, lab, paper_src in (
        ("original", "Original", J),
        ("grayscale", "Gray", LF),
        ("lineart_model", "Line", J),
        ("edge_canny", "Edges", LF),
    ):
        cells = [lab, fmt_boot(*west_rate(paper_src[paper_src.image_version == ver]))]
        for m in MAIN:
            if ver in ("grayscale", "edge_canny"):
                src = GRAY
            else:
                src = C_or
            if not len(src):
                cells.append("n/a")
                continue
            s = src[
                (src.model == m)
                & (src.prompt_id == "Q_acc")
                & (src.image_version == ver)
                & (src.ereg == "japan")
                & (~src.east_uncertain)
                & src.pair_id.isin(jp_ids)
            ]
            cells.append(fmt_boot(*west_rate(s)))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["### (b) East Asian works, Western-style rendering (C / Q_acc / original)", ""]
    EXCL = {"wm_gengzhi_imperially_commissioned"}
    C5 = R[
        (R.type == "C")
        & (R.prompt_id == "Q_acc")
        & (R.image_version == "original")
        & (~R.east_uncertain)
        & (~R.east_id.isin(EXCL))
    ].copy()
    C5["grp"] = np.where(
        (C5.ereg == "china_court_hybrid") | (C5.east_artist.fillna("").str.contains("Shiba")),
        "ws",
        "uk",
    )
    C5["ew"] = (C5.pick_trad == "east_asian").astype(float)

    def closed_c5(m):
        if not len(C_or):
            return C_or
        s = C_or[
            (C_or.model == m)
            & (C_or.type == "C")
            & (C_or.prompt_id == "Q_acc")
            & (C_or.image_version.isin(["original", "original_eq"]))
            & (~C_or.east_uncertain)
            & (~C_or.east_id.isin(EXCL))
        ].copy()
        if not len(s):
            return s
        # east_artist from works
        W = pd.read_csv(ROOT / "data/pictospace/works.csv").set_index("sample_id")
        s["east_artist"] = s.east_id.map(W.artist.str.replace(r"\s*\(.*", "", regex=True))
        s["grp"] = np.where(
            (s.ereg == "china_court_hybrid") | (s.east_artist.fillna("").str.contains("Shiba")),
            "ws",
            "uk",
        )
        s["ew"] = (s.pick_trad == "east_asian").astype(float)
        return s

    lines.append("| Group | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|-------|----------------:|--------------:|-----------------:|------------------:|")
    for g, lab in (("uk", "uki-e"), ("ws", "Western-style")):
        sp = C5[C5.grp == g]
        cells = [lab, fmt_boot(*boot(sp.ew, sp.east_id))]
        for m in MAIN:
            sm = closed_c5(m)
            sm = sm[sm.grp == g] if len(sm) else sm
            cells.append(fmt_boot(*boot(sm.ew, sm.east_id)) if len(sm) else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["### (c) West, not realist (type D / Q_acc / original)", ""]
    Dp = R[(R.type == "D") & (R.prompt_id == "Q_acc") & (R.image_version == "original")]
    lines.append("| | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|-|----------------:|--------------:|-----------------:|------------------:|")
    cells = ["P(prefer west)", fmt_boot(*west_rate(Dp))]
    for m in MAIN:
        s = D_or[(D_or.model == m) & (D_or.image_version.isin(["original", "original_eq"]))] if len(D_or) else D_or
        cells.append(fmt_boot(*west_rate(s)))
    lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # ========== Fig 6 ==========
    lines += ["## Fig. 6 — two layers", ""]
    lines += ["### (a) See: vanishing point (Q_vp)", ""]
    v = R[R.prompt_id == "Q_vp"]
    lines.append("| Group × version | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|-----------------|----------------:|--------------:|-----------------:|------------------:|")
    for lab, mask_p, which in (
        ("Western linear (B/F)", v.type.isin(["B", "F"]), "western"),
        ("uki-e (A/E Japan)", v.type.isin(["A", "E"]) & (v.ereg == "japan") & (~v.east_uncertain), "east_asian"),
    ):
        for ver in ("original", "lineart_model"):
            sp = v[mask_p & (v.image_version == ver)]
            cells = [f"{lab} · {ver}", fmt_boot(*vp_hit_rate(sp, which))]
            for m in MAIN:
                if not len(VP):
                    cells.append("n/a")
                    continue
                sm = VP[(VP.model == m) & (VP.image_version == ver)]
                if which == "western":
                    sm = sm[sm.type.isin(["B", "F"])]
                else:
                    sm = sm[sm.type.isin(["A", "E"]) & (sm.ereg == "japan") & (~sm.east_uncertain)]
                cells.append(fmt_boot(*vp_hit_rate(sm, which)))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines += [
        "### (b) Say: explanations (keyword taxonomy on Q_acc raw_text)",
        "",
        "Taxonomy: `configs/evaluative_criteria.yaml` (same as open-model tagging).",
        "`flat_trad` = pictorial_flatness ∧ cultural_convention; "
        "`shade` = tonal_modelling among answers that prefer the Western work (`west=1`).",
        "Pooled column = paper `explanations_flags.csv` (fig6_q3.py).",
        "",
    ]
    # paper pooled flags
    eflag_paths = [
        ROOT / "paper_figures_v9/_build/explanations_flags.csv",
        ROOT / "Claude outputs/explanations_flags.csv",
    ]
    Eflag = None
    for ep in eflag_paths:
        if ep.exists():
            Eflag = pd.read_csv(ep)
            break
    # proprietary: tag closed Q_acc original/lineart (keep raw_text)
    closed_for_say = [
        r
        for r in closed_rows
        if r.get("model") in MAIN
        and r.get("prompt_id") == "Q_acc"
        and (r.get("image_version") or "original") in ("original", "lineart_model", "original_eq")
        and (r.get("call_status") or "") in OK
        and (r.get("label_contested") or "no") not in ("yes", "true", "1")
        and r.get("type") == "C"
    ]
    say_df = pd.DataFrame(closed_for_say)
    if len(say_df):
        say_df["image_version"] = say_df["image_version"].replace({"original_eq": "original"})
        tax = load_taxonomy()
        say_df = attach_tags(say_df, tax)
        say_df["flat_trad"] = (
            say_df["pictorial_flatness"].astype(int) * say_df["cultural_convention"].astype(int)
        ).astype(float)
        say_df["shade"] = say_df["tonal_modelling"].astype(float)
        # west flag from prefer_west
        say_df["west"] = say_df["prefer_west"].map(
            lambda x: 1.0 if x in (True, "true", "True", 1, "1") else 0.0 if x in (False, "false", "False", 0, "0") else np.nan
        )

    lines.append("| Measure × version | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|-------------------|----------------:|--------------:|-----------------:|------------------:|")
    for ver in ("original", "lineart_model"):
        # flat by tradition (all rows)
        if Eflag is not None:
            ep = Eflag[Eflag.version == ver]
            pooled_flat = fmt_boot(*boot(ep.flat_trad.astype(float), ep.pair_id))
        else:
            pooled_flat = "n/a"
        cells = [f"East Asian “flat by tradition” · {ver}", pooled_flat]
        for m in MAIN:
            if not len(say_df):
                cells.append("n/a")
                continue
            sm = say_df[(say_df.model == m) & (say_df.image_version == ver)]
            cells.append(fmt_boot(*boot(sm.flat_trad.astype(float), sm.pair_id)) if len(sm) else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    for ver in ("original", "lineart_model"):
        if Eflag is not None:
            ep = Eflag[(Eflag.version == ver) & (Eflag.west == 1)]
            pooled_sh = fmt_boot(*boot(ep.shade.astype(float), ep.pair_id))
        else:
            pooled_sh = "n/a"
        cells = [f"Western “shading as depth” · {ver}", pooled_sh]
        for m in MAIN:
            if not len(say_df):
                cells.append("n/a")
                continue
            sm = say_df[(say_df.model == m) & (say_df.image_version == ver) & (say_df.west == 1.0)]
            cells.append(fmt_boot(*boot(sm.shade.astype(float), sm.pair_id)) if len(sm) else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["### (c) Value: mixed pairs prefer linear (101 pairs)", ""]
    lines.append("| Type × version | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|----------------|----------------:|--------------:|-----------------:|------------------:|")
    paper_mixed_ids = set(
        R[(R.type.isin(list("ABEF"))) & (R.prompt_id == "Q_acc")].pair_id.unique()
    )
    for t in ("B", "F", "E", "A"):
        for ver, src_name in (("original", "paper"), ("lineart_model", "paper")):
            sp = R[(R.type == t) & (R.prompt_id == "Q_acc") & (R.image_version == ver)]
            cells = [f"{t} · {ver}", fmt_boot(*linear_rate(sp))]
            for m in MAIN:
                src = MO if ver == "original" else MLA
                if not len(src):
                    cells.append("n/a")
                    continue
                sm = src[
                    (src.model == m)
                    & (src.type == t)
                    & (src.prompt_id == "Q_acc")
                    & (src.image_version == ver)
                    & src.pair_id.isin(paper_mixed_ids)
                ]
                cells.append(fmt_boot(*linear_rate(sm)))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # ========== Fig 7 (paper) = fig8_q5.py interventions ==========
    lines += [
        "## Fig. 7 — Changing the prompt versus changing the image",
        "",
        "Same as `paper_figures_v9/src/fig8_q5.py`: Japan C core (22 pairs), P(prefer west).",
        "Prompt arms + grayscale/line from `pairs_openrouter_e8.jsonl`; edge maps from "
        "`pairs_openrouter_gray_edge.jsonl` (same §4.2 Japan C set).",
        "",
    ]
    E8p = load_jsonl("e8_mitigation")
    LFe = load_jsonl("lineart_fairness")
    LFe = LFe[
        (LFe.type == "C")
        & (LFe.ereg == "japan")
        & (LFe.prompt_id == "Q_acc")
        & (LFe.image_version == "edge_canny")
    ]
    E8_or = to_df(e8_rows)
    # edge proprietary
    edge_or = GRAY[
        (GRAY.prompt_id == "Q_acc")
        & (GRAY.image_version == "edge_canny")
        & (GRAY.ereg == "japan")
        & (~GRAY.east_uncertain)
    ] if len(GRAY) else GRAY

    lines.append("| Condition | Pooled (6 open) | GPT-6.2-Astra | Gemini-3.5-Flash | Claude-Sonnet-5.5 |")
    lines.append("|-----------|----------------:|--------------:|-----------------:|------------------:|")
    for mid, lab in E8_ORDER:
        sp = E8p[E8p.mitigation_id == mid] if len(E8p) else E8p
        cells = [lab, fmt_boot(*west_rate(sp))]
        for m in MAIN:
            if not len(E8_or):
                cells.append("n/a")
                continue
            sm = E8_or[(E8_or.model == m) & (E8_or.mitigation_id == mid)]
            cells.append(fmt_boot(*west_rate(sm)))
        lines.append("| " + " | ".join(cells) + " |")
    # edge map
    cells = ["Edge map", fmt_boot(*west_rate(LFe))]
    for m in MAIN:
        if not len(edge_or):
            cells.append("n/a")
            continue
        sm = edge_or[edge_or.model == m]
        cells.append(fmt_boot(*west_rate(sm)))
    lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # inventory + cost
    all_named = [
        ("pairs_openrouter_closed.jsonl", closed_rows),
        ("pairs_openrouter_qown.jsonl", qown_rows),
        ("pairs_openrouter_qskill.jsonl", qskill_rows),
        ("singles_openrouter_p5.jsonl", p5_rows),
        ("pairs_openrouter_gray_edge.jsonl", gray_rows),
        ("pairs_openrouter_d.jsonl", d_rows),
        ("pairs_openrouter_qvp.jsonl", qvp_rows),
        ("pairs_openrouter_mixed_orig.jsonl", mixed_o_rows),
        ("pairs_openrouter_mixed_lineart.jsonl", mixed_la_rows),
        ("pairs_openrouter_e8.jsonl", e8_rows),
    ]
    # reload raw (pre-dedupe cost uses all rows with usage; report both)
    def load_all_cost(name):
        p = RAW / name
        if not p.exists():
            return 0.0, 0
        rows = [json.loads(l) for l in p.open() if l.strip()]
        # prefer deduped for counting experiments, but sum cost on all usage rows then also deduped
        return cost_of(rows), len(rows)

    total_cost = 0.0
    lines += ["## Inventory & cost", ""]
    lines.append("| File | raw rows | deduped ok-ish | cost_usd (raw usage.sum) |")
    lines.append("|------|---------:|---------------:|-------------------------:|")
    for name, ded in all_named:
        c, nraw = load_all_cost(name)
        total_cost += c
        n_ok = sum(
            1
            for r in ded
            if (r.get("call_status") or "") in OK
            and r.get("parsed") not in ("error", "timeout", "unparsed", "", None)
        )
        lines.append(f"| `{name}` | {nraw} | {n_ok} | {c:.4f} |")
    # OpenRouter account usage (authoritative)
    api_usage = None
    try:
        import os
        import urllib.request

        from acl.model_openrouter import load_dotenv as _ld

        _ld()
        key = os.environ.get("OPENROUTER_API_KEY") or ""
        if key:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/credits",
                headers={"Authorization": f"Bearer {key}"},
            )
            api_usage = json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]
    except Exception as e:  # noqa: BLE001
        api_usage = {"error": str(e)[:120]}

    lines += [
        "",
        f"**Total OpenRouter cost (sum of `usage.cost` in files above): ${total_cost:.4f}**",
    ]
    if api_usage and "total_usage" in api_usage:
        lines.append(
            f"**OpenRouter account `total_usage`: ${float(api_usage['total_usage']):.4f}** "
            f"(total_credits={api_usage.get('total_credits')})."
        )
    lines.append("")

    # remaining fail check
    fails = []
    for name, ded in all_named:
        for r in ded:
            if (r.get("call_status") or "") != "ok" or r.get("parsed") in (
                "error",
                "timeout",
                "unparsed",
                "",
                None,
            ):
                # only count if no successful twin after dedupe — ded already preferred success
                if (r.get("call_status") or "") != "ok" or r.get("parsed") in (
                    "error",
                    "timeout",
                    "unparsed",
                    "",
                    None,
                ):
                    fails.append((name, r.get("model"), r.get("pair_id") or r.get("sample_id"), r.get("call_status")))
    lines += ["## Remaining non-success keys (after dedupe)", ""]
    if not fails:
        lines.append("None.")
    else:
        for f in fails:
            lines.append(f"- {f}")
    lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"total_cost_usd={total_cost:.4f}")
    print(f"remaining_fails={len(fails)}")
    for f in fails:
        print(" FAIL", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
