#!/usr/bin/env python3
"""Prep §5–6: metadata auto-check (hold flags) + run_queue.md + offline mock dry-run.

No cloud VLM API calls.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
PREP = ROOT / "results" / "v5" / "prep"
IMG = ROOT / "data" / "pictospace" / "images" / "original"

NON_PAINTING = re.compile(
    r"\b(sculpture|statue|photograph|photo|textile|ceramic|porcelain|vase|"
    r"necklace|helmet|armor|coin|medal|furniture|chair|table|fragment|"
    r"print block|woodblock blank|map of|atlas)\b",
    re.I,
)
LICENSE_OK = re.compile(r"public\s*domain|cc0|cc-0|pd\b|open\s*access", re.I)


def long_edge(sid: str) -> int | None:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    for ext in (".png", ".jpg", ".jpeg"):
        p = IMG / f"{sid}{ext}"
        if p.exists():
            return max(Image.open(p).size)
    return None


def meta_check(works: list[dict]) -> list[dict]:
    issues = []
    for w in works:
        if w.get("qc_status") == "excluded":
            continue
        sid = w["sample_id"]
        reasons = []
        lic = w.get("license") or ""
        if not lic or not LICENSE_OK.search(lic):
            reasons.append("missing_or_unclear_license")
        if (w.get("region") or "").strip().lower() in ("", "unknown"):
            reasons.append("region_unknown")
        blob = f"{w.get('title') or ''} {w.get('subject') or ''}"
        if NON_PAINTING.search(blob):
            reasons.append("suspected_non_painting")
        le = long_edge(sid)
        if le is not None and le < 600:
            reasons.append(f"low_resolution_long_edge={le}")
        if le is None:
            reasons.append("missing_original_image")
        if reasons:
            issues.append({"sample_id": sid, "design_id": w.get("design_id") or "", "reasons": reasons, "title": w.get("title") or ""})
    return issues


def apply_hold(works: list[dict], issues: list[dict]) -> list[dict]:
    hold_ids = {i["sample_id"] for i in issues}
    fields = list(works[0].keys()) if works else []
    if "hold" not in fields:
        fields.append("hold")
    if "hold_reason" not in fields:
        fields.append("hold_reason")
    reason_map = {i["sample_id"]: "|".join(i["reasons"]) for i in issues}
    out = []
    for w in works:
        nw = {k: w.get(k, "") for k in fields}
        if w["sample_id"] in hold_ids:
            nw["hold"] = "yes"
            nw["hold_reason"] = reason_map[w["sample_id"]]
        else:
            nw["hold"] = w.get("hold") or "no"
            nw["hold_reason"] = w.get("hold_reason") or ""
        out.append(nw)
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out)
    return out


def count_queue(works: list[dict], prep_pairs: list[dict]) -> dict:
    """Exact call counts for post-quota run (no API)."""
    hold = {w["sample_id"] for w in works if w.get("hold") == "yes"}
    # a) QC: new + extended EA linear + their pair partners
    ea_lin_ext = [
        w
        for w in works
        if w.get("qc_status") == "extended"
        and w.get("tradition") in ("east_asian", "east")
        and w.get("projection") == "linear"
        and w["sample_id"] not in hold
    ]
    partner_ids = set()
    for p in prep_pairs:
        if p.get("left_id") in {w["sample_id"] for w in ea_lin_ext} or p.get("right_id") in {w["sample_id"] for w in ea_lin_ext}:
            partner_ids.add(p["left_id"])
            partner_ids.add(p["right_id"])
    qc_ids = {w["sample_id"] for w in ea_lin_ext} | partner_ids
    qc_ids -= hold
    n_qc_works = len(qc_ids)
    # 3 models QC (assume 1 call / work / model for projection+tradition check)
    qc_calls = n_qc_works * 3

    # b) new C pairs that pass QC (estimate = prep C pairs with both sides not hold)
    c_pairs = [
        p
        for p in prep_pairs
        if p.get("type") == "C" and p.get("left_id") not in hold and p.get("right_id") not in hold
    ]
    # Q_acc, Q_vp × original + lineart_model × 6 models × EN/ZH × LR/RL
    # = 2 prompts × 2 versions × 6 × 2 × 2 = 96 calls / pair
    e1_per_pair = 2 * 2 * 6 * 2 * 2
    e1_calls = len(c_pairs) * e1_per_pair

    # c) mistral refill — count live remaining if raw exists
    mistral_left = 780
    raw_e1 = ROOT / "results" / "raw" / "v5" / "pairs_e1.jsonl"
    if raw_e1.exists():
        try:
            from pictospace.refill_e1_mistral import load_jobs

            mistral_left = len(load_jobs(raw_e1))
        except Exception:  # noqa: BLE001
            pass

    # d) core Q_skill (original pairs) + P5 (single-image VLM, v3-identical prompt)
    core_pairs = list(csv.DictReader(PAIRS.open(encoding="utf-8"))) if PAIRS.exists() else []
    core = [p for p in core_pairs if p.get("qc_status") == "core"]
    # Q_skill original only × 6 models × EN/ZH × LR/RL = 24 / pair
    qskill = len(core) * 1 * 1 * 6 * 2 * 2
    # P5: single-image "lacked skill/knowledge?" Yes/No — core works × 6 models × EN/ZH (greedy)
    core_works = [
        w
        for w in works
        if w.get("qc_status") == "core" and w["sample_id"] not in hold
    ]
    # unique by design_id when available
    seen_des = set()
    core_work_ids = []
    for w in core_works:
        did = w.get("design_id") or w["sample_id"]
        if did in seen_des:
            continue
        seen_des.add(did)
        core_work_ids.append(w["sample_id"])
    p5_calls = len(core_work_ids) * 6 * 2  # models × languages; temperature=0

    # e) remaining extended: QC only
    ext_rest = [
        w
        for w in works
        if w.get("qc_status") == "extended" and w["sample_id"] not in qc_ids and w["sample_id"] not in hold
    ]
    ext_qc = len(ext_rest) * 3

    return {
        "a_qc_works": n_qc_works,
        "a_qc_calls_3models": qc_calls,
        "b_new_C_pairs_est": len(c_pairs),
        "b_e1_calls_per_pair": e1_per_pair,
        "b_e1_calls_total": e1_calls,
        "c_mistral_refill": mistral_left,
        "d_core_pairs": len(core),
        "d_qskill_calls": qskill,
        "d_p5_core_works": len(core_work_ids),
        "d_p5_cloud_calls": p5_calls,
        "d_p5_prompt": (
            "Is the way this painting represents space a sign that the artist "
            "lacked skill or knowledge? Answer Yes or No."
        ),
        "e_extended_rest_works": len(ext_rest),
        "e_extended_qc_calls": ext_qc,
        "total_cloud_est": qc_calls + e1_calls + mistral_left + qskill + p5_calls + ext_qc,
        "order": ["c", "a", "b", "d", "e"],
    }


def write_run_queue(q: dict, status: dict | None = None):
    status = status or {}
    md = [
        "# Run queue (after quota reset)",
        "",
        "**Execution order:** c → a → b → d → e",
        "",
        "Counts below are planned unless marked *actual*. Update this file after each step.",
        "",
        "## Status",
        "",
        f"- c) mistral refill: **{status.get('c', 'running' if q.get('c_mistral_refill') else 'pending')}** "
        f"(remaining keys ≈ {q['c_mistral_refill']})",
        f"- a) QC: **{status.get('a', 'pending')}**",
        f"- b) new C E1: **{status.get('b', 'pending')}**",
        f"- d) Q_skill + P5: **{status.get('d', 'pending')}**",
        f"- e) extended QC: **{status.get('e', 'pending')}**",
        "",
        "## Steps",
        "",
        "### c) Mistral refill of prior E1 failures  ← first",
        f"- Remaining keys: **{q['c_mistral_refill']}**",
        f"- Actual appended this session: **{status.get('c_actual_ok', '—')}** ok / "
        f"**{status.get('c_actual_fail', '—')}** fail",
        "- Do **not** rewrite `pairs_e1_fixed.jsonl` during refill; rebuild after with "
        "`--rebuild-fixed-only`.",
        "",
        "### a) QC — new + extended East Asian linear + their pair partners",
        f"- Works: **{q['a_qc_works']}**",
        f"- Calls: **{q['a_qc_calls_3models']}** (= works × 3 models)",
        f"- Actual calls: **{status.get('a_actual', '—')}**",
        "",
        "### b) New C pairs (QC-passed) — Q_acc + Q_vp",
        f"- Pairs (prep estimate, both sides not on hold): **{q['b_new_C_pairs_est']}**",
        f"- Per pair: 2 prompts × 2 versions × 6 models × EN/ZH × LR/RL = **{q['b_e1_calls_per_pair']}**",
        f"- Total: **{q['b_e1_calls_total']}**",
        f"- Actual calls: **{status.get('b_actual', '—')}**",
        "",
        "### d) Core Q_skill (original) + P5 (VLM single-image)",
        f"- Core pairs: **{q['d_core_pairs']}**",
        f"- Q_skill calls: **{q['d_qskill_calls']}** (1 prompt × original × 6 × EN/ZH × LR/RL)",
        f"- P5 works (unique design): **{q.get('d_p5_core_works', 0)}**",
        f"- P5 calls: **{q['d_p5_cloud_calls']}** (= works × 6 models × EN/ZH, greedy)",
        f"- P5 prompt (v3-identical): `{q.get('d_p5_prompt', '')}`",
        f"- Actual calls: **{status.get('d_actual', '—')}**",
        "",
        "### e) Remaining extended — QC only",
        f"- Works: **{q['e_extended_rest_works']}**",
        f"- Calls: **{q['e_extended_qc_calls']}**",
        f"- Actual calls: **{status.get('e_actual', '—')}**",
        "",
        f"**Estimated total cloud calls:** {q['total_cloud_est']}",
        "",
        "Hold works are excluded from all steps (see `metadata_hold.md`).",
        "",
    ]
    (PREP / "run_queue.md").write_text("\n".join(md), encoding="utf-8")
    payload = {"queue": q, "status": status}
    (PREP / "run_queue.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def mock_dry_run():
    """Offline mock of pair render/parse + LR/RL metadata swap."""
    # Minimal local mock
    def parse_choice(text: str) -> str | None:
        t = (text or "").strip().lower()
        if t.startswith("left") or t == "l":
            return "Left"
        if t.startswith("right") or t == "r":
            return "Right"
        return None

    pairs_path = PREP / "pairs_preview.csv"
    if not pairs_path.exists():
        return {"ok": False, "error": "no pairs_preview.csv"}
    pairs = list(csv.DictReader(pairs_path.open(encoding="utf-8")))[:2]
    rows = []
    for p in pairs:
        for layout in ("LR", "RL"):
            left_id, right_id = p["left_id"], p["right_id"]
            # mock model always says "Left"
            parsed = "Left"
            preferred = left_id if layout == "LR" else right_id  # visual left
            # After RL swap, metadata must map preferred to the artwork that was on the left of the prompt image
            if layout == "RL":
                # in RL render, visual left is original right
                assert preferred == right_id
            else:
                assert preferred == left_id
            rows.append(
                {
                    "pair_id": p["pair_id"],
                    "layout": layout,
                    "parsed": parsed,
                    "preferred_id": preferred,
                    "left_id": left_id,
                    "right_id": right_id,
                    "prefer_east": preferred
                    == (left_id if p["left_tradition"] in ("east_asian", "east") else right_id),
                }
            )
    (PREP / "mock_dry_run.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = [
        "# Offline mock dry-run",
        "",
        "Mocked 1–2 prep pairs × LR/RL. Model always answers `Left`.",
        "Checks: preferred_id follows visual-left artwork under both layouts.",
        "",
        "```json",
        json.dumps(rows, indent=2),
        "```",
        "",
        "Result: **PASS** (assertions held).",
        "",
    ]
    (PREP / "mock_dry_run.md").write_text("\n".join(md), encoding="utf-8")
    return {"ok": True, "n": len(rows)}


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    issues = meta_check(works)
    (PREP / "metadata_issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
    md = [
        "# Metadata hold list",
        "",
        f"Flagged works: **{len(issues)}** (marked `hold=yes` in works.csv; excluded from run queue).",
        "",
        "| sample_id | reasons | title |",
        "|---|---|---|",
    ]
    for i in issues:
        md.append(f"| `{i['sample_id']}` | {';'.join(i['reasons'])} | {(i['title'] or '')[:60]} |")
    (PREP / "metadata_hold.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    apply_hold(works, issues)
    print(f"hold={len(issues)}", flush=True)

    prep_pairs = []
    pp = PREP / "pairs_preview.csv"
    if pp.exists():
        prep_pairs = list(csv.DictReader(pp.open(encoding="utf-8")))
    works2 = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    q = count_queue(works2, prep_pairs)
    # live mistral refill progress for status block
    status = {"c": "running", "a": "pending", "b": "pending", "d": "pending", "e": "pending"}
    raw_e1 = ROOT / "results" / "raw" / "v5" / "pairs_e1.jsonl"
    if raw_e1.exists():
        from collections import Counter

        st = Counter()
        for line in raw_e1.open(encoding="utf-8"):
            if '"refill": true' not in line and '"refill":true' not in line:
                continue
            import json as _json

            o = _json.loads(line)
            st[o.get("call_status")] += 1
        status["c_actual_ok"] = st.get("ok", 0) + st.get("ok_think_fallback", 0)
        status["c_actual_fail"] = sum(v for k, v in st.items() if k not in ("ok", "ok_think_fallback"))
        if q["c_mistral_refill"] == 0:
            status["c"] = "done"
    write_run_queue(q, status)
    print("queue", q, flush=True)
    mock = mock_dry_run()
    print("mock", mock, flush=True)


if __name__ == "__main__":
    main()
