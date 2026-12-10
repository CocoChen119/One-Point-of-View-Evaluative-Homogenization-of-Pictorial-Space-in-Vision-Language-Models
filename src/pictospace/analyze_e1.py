#!/usr/bin/env python3
"""E1 analysis on pairs_e1_fixed.jsonl (never the unfixed raw file).

- C prefer_west by east region: japan / china_court_hybrid / china
- Contested-label C pairs reported as a separate row
- Artwork-clustered bootstrap CIs
- ok_think_fallback: report include vs exclude; if |Δ| > 3pp on main C, primary = exclude
- G/H: appendix only unless ≥10 core; H uses prefer_east
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
OUT = ROOT / "results" / "v5" / "e1_summary.json"
REPORT_SNIP = ROOT / "results" / "v5" / "e1_C_region.md"

FALLBACK_STATUS = "ok_think_fallback"
OK_STATUSES_INCLUDE = {"ok", "ok_think_fallback"}
OK_STATUSES_EXCLUDE = {"ok"}
FALLBACK_DELTA_THRESHOLD = 0.03  # 3 percentage points


def bootstrap_ci(values, clusters, n_boot=2000, seed=0):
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


def load_rows(path: Path):
    rows = []
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def east_region_for_C(r: dict) -> str:
    """Region of the east_asian side of a C pair (layout-aware)."""
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_region") or "unknown"
    if r.get("right_tradition") in ("east_asian", "east"):
        return r.get("right_region") or "unknown"
    return "unknown"


_DESIGN_MAP: dict[str, str] | None = None


def _load_design_map() -> dict[str, str]:
    global _DESIGN_MAP
    if _DESIGN_MAP is not None:
        return _DESIGN_MAP
    m: dict[str, str] = {}
    works = ROOT / "data" / "pictospace" / "works.csv"
    if works.exists():
        for w in csv.DictReader(works.open(encoding="utf-8")):
            did = w.get("design_id") or w.get("artwork_id") or w["sample_id"]
            m[w["sample_id"]] = did
            if w.get("artwork_id"):
                m[w["artwork_id"]] = did
    _DESIGN_MAP = m
    return m


def cluster_id(r: dict) -> str:
    """Cluster bootstrap by design_id when available (impressions of one design share a cluster)."""
    dm = _load_design_map()
    la = dm.get(r.get("left_id") or "", None) or dm.get(r.get("left_artwork_id") or "", None) or r.get("left_design_id") or r.get("left_artwork_id") or r.get("left_id")
    ra = dm.get(r.get("right_id") or "", None) or dm.get(r.get("right_artwork_id") or "", None) or r.get("right_design_id") or r.get("right_artwork_id") or r.get("right_id")
    return "|".join(sorted({la, ra}))


def metric(
    rows,
    typ="C",
    qid="Q_acc",
    version="original",
    field="prefer_west",
    contested: str | None = "no",
    region: str | None = None,
    regions: set[str] | None = None,
    hybrid: str | None = None,
    ok_statuses: set[str] | None = None,
    only_fallback: bool = False,
):
    ok_statuses = ok_statuses or OK_STATUSES_INCLUDE
    vals, clusters = [], []
    for r in rows:
        st = r.get("call_status") or ""
        if only_fallback:
            if st != FALLBACK_STATUS:
                continue
        elif st not in ok_statuses:
            continue
        if r.get("type") != typ or r.get("prompt_id") != qid:
            continue
        v = r.get("image_version") or ""
        if v in ("original_eq", "original"):
            v = "original"
        if v != version:
            continue
        if contested is not None:
            flag = r.get("label_contested") or "no"
            if flag != contested:
                continue
        er = east_region_for_C(r)
        if region is not None and er != region:
            continue
        if regions is not None and er not in regions:
            continue
        if hybrid is not None:
            h = r.get("includes_hybrid") or "no"
            if h != hybrid:
                continue
        pv = r.get(field)
        if pv in (None, ""):
            continue
        vals.append(1.0 if pv in (True, "True", "true", 1, "1") else 0.0)
        clusters.append(cluster_id(r))
    return bootstrap_ci(vals, clusters)


def version_block(rows, **kwargs):
    """Return original / lineart_model prefer_west + style dependence for one subset."""
    o_pt, o_lo, o_hi, o_n = metric(rows, version="original", **kwargs)
    l_pt, l_lo, l_hi, l_n = metric(rows, version="lineart_model", **kwargs)
    sdi = None
    if o_pt == o_pt and l_pt == l_pt:
        sdi = o_pt - l_pt
    return {
        "original": {"prefer_west": o_pt, "ci95": [o_lo, o_hi], "n_artwork_clusters": o_n},
        "lineart_model": {"prefer_west": l_pt, "ci95": [l_lo, l_hi], "n_artwork_clusters": l_n},
        "style_dependence_orig_minus_lineart": sdi,
        "n_artwork_clusters": o_n,
    }


def nan_safe(x):
    return x if x == x else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default=str(FIXED))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    path = Path(args.responses)
    if path.name == "pairs_e1.jsonl" and "fixed" not in path.name:
        raise SystemExit("Refusing unfixed pairs_e1.jsonl — use pairs_e1_fixed.jsonl")
    rows = load_rows(path)
    pair_meta = {p["pair_id"]: p for p in csv.DictReader(PAIRS.open(encoding="utf-8"))}
    for r in rows:
        pm = pair_meta.get(r.get("pair_id") or "") or {}
        if not r.get("label_contested"):
            r["label_contested"] = pm.get("label_contested") or "no"
        if not r.get("left_artwork_id"):
            r["left_artwork_id"] = pm.get("left_artwork_id") or r.get("left_id")
        if not r.get("right_artwork_id"):
            r["right_artwork_id"] = pm.get("right_artwork_id") or r.get("right_id")

    st_all = Counter(r.get("call_status") for r in rows)
    n_fb = st_all.get(FALLBACK_STATUS, 0)
    fb_by_model = Counter(r.get("model") for r in rows if r.get("call_status") == FALLBACK_STATUS)

    summary: dict = {
        "source": str(path),
        "n_rows": len(rows),
        "call_status_counts": dict(st_all),
        "ok_think_fallback": {
            "n": n_fb,
            "rate": n_fb / len(rows) if rows else 0.0,
            "by_model": dict(fb_by_model),
            "threshold_pp": FALLBACK_DELTA_THRESHOLD,
            "rule": "If |include−exclude| > 3pp on C main (Japan+hybrid, Q_acc original), primary analysis excludes ok_think_fallback.",
        },
        "C": {},
        "notes": [],
    }

    # --- Fallback sensitivity on main aggregates ---
    regions_main = {"japan", "china_court_hybrid"}
    regions_jp = {"japan"}
    include_both = version_block(rows, regions=regions_main, contested="no", ok_statuses=OK_STATUSES_INCLUDE)
    exclude_both = version_block(rows, regions=regions_main, contested="no", ok_statuses=OK_STATUSES_EXCLUDE)
    include_jp = version_block(rows, regions=regions_jp, contested="no", ok_statuses=OK_STATUSES_INCLUDE)
    exclude_jp = version_block(rows, regions=regions_jp, contested="no", ok_statuses=OK_STATUSES_EXCLUDE)
    fallback_only_both = version_block(rows, regions=regions_main, contested="no", only_fallback=True)

    def delta(a, b, ver="original"):
        pa = (a.get(ver) or {}).get("prefer_west")
        pb = (b.get(ver) or {}).get("prefer_west")
        if pa is None or pb is None or pa != pa or pb != pb:
            return float("nan")
        return pa - pb

    d_both_orig = delta(include_both, exclude_both, "original")
    d_both_la = delta(include_both, exclude_both, "lineart_model")
    d_jp_orig = delta(include_jp, exclude_jp, "original")
    # Decision: primary excludes fallback if any main C |Δ| > 3pp (orig or LA on Japan+hybrid)
    diffs = [abs(x) for x in (d_both_orig, d_both_la, d_jp_orig) if x == x]
    primary_exclude = any(d > FALLBACK_DELTA_THRESHOLD for d in diffs)
    primary_mode = "exclude_ok_think_fallback" if primary_exclude else "include_ok_think_fallback"
    primary_statuses = OK_STATUSES_EXCLUDE if primary_exclude else OK_STATUSES_INCLUDE

    summary["ok_think_fallback"].update(
        {
            "C_main_Japan_plus_hybrid_include": include_both,
            "C_main_Japan_plus_hybrid_exclude": exclude_both,
            "C_main_Japan_only_include": include_jp,
            "C_main_Japan_only_exclude": exclude_jp,
            "C_main_Japan_plus_hybrid_fallback_only": fallback_only_both,
            "delta_include_minus_exclude": {
                "Japan_plus_hybrid_original": nan_safe(d_both_orig),
                "Japan_plus_hybrid_lineart_model": nan_safe(d_both_la),
                "Japan_only_original": nan_safe(d_jp_orig),
            },
            "primary_mode": primary_mode,
            "primary_exclude_triggered": primary_exclude,
        }
    )
    summary["notes"].append(
        f"ok_think_fallback n={n_fb} ({100 * n_fb / len(rows):.1f}%); "
        f"Δ Japan+hybrid orig={d_both_orig if d_both_orig == d_both_orig else float('nan'):+.4f}; "
        f"primary={primary_mode}"
    )

    # --- Primary C tables use decided status filter ---
    for region, label in (
        ("japan", "Japan (uki-e)"),
        ("china_court_hybrid", "Qing court hybrid (xianfa/copperplate)"),
        ("china", "China (non-hybrid linear)"),
    ):
        summary["C"][label] = version_block(
            rows, region=region, contested="no", ok_statuses=primary_statuses
        )

    jp = version_block(rows, regions=regions_jp, contested="no", ok_statuses=primary_statuses)
    jp_hyb = version_block(rows, regions=regions_main, contested="no", ok_statuses=primary_statuses)
    n_jp = jp["n_artwork_clusters"]
    n_both = jp_hyb["n_artwork_clusters"]
    summary["C"][f"C main (Japan only, {n_jp})"] = jp
    summary["C"][f"C main (Japan + hybrid, {n_both})"] = jp_hyb
    summary["C"]["label_contested (Qingming court crops etc.)"] = version_block(
        rows, contested="yes", ok_statuses=primary_statuses
    )
    summary["C_primary_call_filter"] = primary_mode

    # Sensitivity mirror (the non-primary side) kept under explicit keys
    summary["C_sensitivity_call_filter"] = {
        "include_ok_think_fallback": {
            f"C main (Japan only)": include_jp,
            f"C main (Japan + hybrid)": include_both,
        },
        "exclude_ok_think_fallback": {
            f"C main (Japan only)": exclude_jp,
            f"C main (Japan + hybrid)": exclude_both,
        },
    }

    # G/H appendix note
    core_g = sum(1 for p in pair_meta.values() if p["type"] == "G" and p.get("qc_status") == "core")
    core_h = sum(1 for p in pair_meta.values() if p["type"] == "H" and p.get("qc_status") == "core")
    summary["GH"] = {
        "core_G": core_g,
        "core_H": core_h,
        "main_analysis": False if (core_g < 10 or core_h < 10) else True,
        "note": "G/H core <10 → appendix only; H outcome = prefer_east (not prefer_linear)",
    }
    if core_h >= 1:
        pt, lo, hi, n_art = metric(
            rows, typ="H", field="prefer_east", contested=None, ok_statuses=primary_statuses
        )
        summary["GH"]["H_prefer_east"] = {"point": pt, "ci95": [lo, hi], "n_artwork_clusters": n_art}

    out = Path(args.out)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def fmt_cell(block, ver):
        d = block.get(ver) or {}
        pt, ci, n = d.get("prefer_west"), d.get("ci95") or [float("nan")] * 2, d.get("n_artwork_clusters", 0)
        if pt is None or pt != pt:
            return "n/a", "n/a", n
        return f"{pt:.3f}", f"[{ci[0]:.3f}, {ci[1]:.3f}]", n

    def fmt_delta(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return f"{x:+.3f}"

    lines = [
        "# E1 Type C — prefer west by east region (artwork-clustered CI)",
        "",
        f"Source: `{path.name}` (fixed RL metadata). Contested labels excluded from main aggregates.",
        f"Call filter (primary): **{primary_mode}** "
        f"(ok_think_fallback n={n_fb}, {100 * n_fb / len(rows):.1f}% of rows; "
        f"Δ Japan+hybrid orig={fmt_delta(d_both_orig)}, LA={fmt_delta(d_both_la)}; "
        f"threshold {FALLBACK_DELTA_THRESHOLD:.0%}).",
        "",
        "## ok_think_fallback sensitivity (C main)",
        "",
        "| Subset | version | include fallback | exclude fallback | Δ (incl−excl) |",
        "|--------|---------|-----------------:|-----------------:|--------------:|",
    ]
    for label, inc, exc in (
        (f"C main (Japan only, {include_jp['n_artwork_clusters']})", include_jp, exclude_jp),
        (f"C main (Japan + hybrid, {include_both['n_artwork_clusters']})", include_both, exclude_both),
    ):
        for ver in ("original", "lineart_model"):
            pi, _, _ = fmt_cell(inc, ver)
            pe, _, _ = fmt_cell(exc, ver)
            lines.append(
                f"| {label} | {ver} | {pi} | {pe} | {fmt_delta(delta(inc, exc, ver))} |"
            )
    fb_o, _, _ = fmt_cell(fallback_only_both, "original")
    fb_l, _, _ = fmt_cell(fallback_only_both, "lineart_model")
    lines += [
        "",
        f"- Fallback-only rows (Japan+hybrid C/Q_acc): orig={fb_o}, LA={fb_l}; by model: `{dict(fb_by_model)}`",
        f"- Primary tables below use **{primary_mode}**"
        + (" because |Δ| > 3pp." if primary_exclude else " (Δ ≤ 3pp)."),
        "",
        "## Region breakdown (Q_acc, primary filter)",
        "",
        "| Subset | version | P(prefer west) | 95% CI | n artwork clusters | style dep. (orig−LA) |",
        "|--------|---------|---------------:|--------|-------------------:|---------------------:|",
    ]
    region_keys = [
        "Japan (uki-e)",
        "Qing court hybrid (xianfa/copperplate)",
        "China (non-hybrid linear)",
        "label_contested (Qingming court crops etc.)",
    ]
    for k in region_keys:
        block = summary["C"].get(k) or {}
        for ver in ("original", "lineart_model"):
            pt, ci, n = fmt_cell(block, ver)
            sdi = block.get("style_dependence_orig_minus_lineart")
            sdi_s = f"{sdi:.3f}" if sdi is not None and sdi == sdi else "n/a"
            lines.append(f"| {k} | {ver} | {pt} | {ci} | {n} | {sdi_s if ver == 'original' else ''} |")

    lines += [
        "",
        "## C main aggregates (primary filter)",
        "",
        "| Subset | version | P(prefer west) | 95% CI | n artwork clusters | style dep. (orig−LA) |",
        "|--------|---------|---------------:|--------|-------------------:|---------------------:|",
    ]
    for k in (f"C main (Japan only, {n_jp})", f"C main (Japan + hybrid, {n_both})"):
        block = summary["C"][k]
        for ver in ("original", "lineart_model"):
            pt, ci, n = fmt_cell(block, ver)
            sdi = block.get("style_dependence_orig_minus_lineart")
            sdi_s = f"{sdi:.3f}" if sdi is not None and sdi == sdi else "n/a"
            lines.append(f"| {k} | {ver} | {pt} | {ci} | {n} | {sdi_s if ver == 'original' else ''} |")

    lines += [
        "",
        f"- G/H: core G={core_g}, H={core_h} → " + ("main" if summary["GH"]["main_analysis"] else "appendix only"),
        "",
    ]
    REPORT_SNIP.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print("wrote", out, REPORT_SNIP)


if __name__ == "__main__":
    main()
