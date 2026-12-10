#!/usr/bin/env python3
"""Pre-run metadata corrections (no cloud VLM). Safe while mistral refill runs."""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.vp_check import convergence_score  # noqa: E402

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
PREP = ROOT / "results" / "v5" / "prep"
LOG = PREP / "meta_corrections.md"
VP_GATE = 0.480

UTAMARO_CHUSHINGURA = [
    "cleveland_103284",
    "cleveland_103237",
    "cleveland_103287",
    "cleveland_103288",
    "cleveland_103289",
    "cleveland_118846",
]
MASAYOSHI_ARTIST_IDS = [
    "aic_180074",
    "aic_180075",
    "aic_180076",
    "aic_180079",
    "aic_180082",
]
NON_EA_RE = re.compile(
    r"\b(nazca|peru|peruvian|inca|inca\b|maya|mayan|aztec|egypt|egyptian|"
    r"nubia|nubian|mesopotam|assyria|babylon|greek|roman\b|etruscan|"
    r"celtic|viking|norse|africa|african|oceanic|polynesia|maori|"
    r"aboriginal|pre-?columbian|andes|moche|chim[uú]|paracas)\b",
    re.I,
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(sid: str) -> Path | None:
    for base in (ORIG, ROOT / "data" / "images" / "original"):
        for ext in (".png", ".jpg", ".jpeg"):
            p = base / f"{sid}{ext}"
            if p.exists():
                return p
    return None


def exclude(w: dict, reason: str, *, tradition: str | None = None, projection: str = "not_applicable") -> dict:
    w = dict(w)
    if tradition is not None:
        w["tradition"] = tradition
    w["projection"] = projection
    w["qc_status"] = "excluded"
    w["system"] = "unclear"
    w["exclusion_reason"] = reason
    w["label_basis"] = reason
    return w


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    fields = list(rows[0].keys()) if rows else []
    if "exclusion_reason" not in fields:
        fields.append("exclusion_reason")
    by = {r["sample_id"]: r for r in rows}
    log: list[dict] = []

    # 1) Nazca vessel
    if "aic_91415" in by:
        by["aic_91415"] = exclude(
            by["aic_91415"],
            "non_east_asian_object",
            tradition="other",
            projection="not_applicable",
        )
        log.append({"sample_id": "aic_91415", "action": "exclude", "reason": "non_east_asian_object"})

    # 2) Masayoshi artist fill
    for sid in MASAYOSHI_ARTIST_IDS:
        if sid not in by:
            log.append({"sample_id": sid, "action": "missing"})
            continue
        by[sid]["artist"] = "Kitao Masayoshi"
        log.append({"sample_id": sid, "action": "artist=Kitao Masayoshi"})

    # 3) Utamaro Chushingura vp gate
    for sid in UTAMARO_CHUSHINGURA:
        w = by.get(sid)
        if not w:
            log.append({"sample_id": sid, "action": "missing"})
            continue
        src = resolve(sid)
        if not src:
            by[sid] = exclude(w, "no_strong_convergence|missing_image")
            log.append({"sample_id": sid, "action": "exclude", "reason": "missing_image"})
            continue
        geo = convergence_score(str(src))
        vp = float(geo.get("vp_score") or 0)
        w["vp_score_geo"] = str(vp)
        if vp > VP_GATE:
            basis = w.get("label_basis") or ""
            tag = f"vp_gate_pass:{vp:.3f}>{VP_GATE:.3f}"
            if "vp_gate_pass" not in basis:
                w["label_basis"] = (basis + "|" + tag).strip("|")
            by[sid] = w
            log.append({"sample_id": sid, "action": "keep_linear", "vp": round(vp, 4)})
        else:
            by[sid] = exclude(w, "no_strong_convergence")
            by[sid]["vp_score_geo"] = str(vp)
            log.append({"sample_id": sid, "action": "exclude", "reason": "no_strong_convergence", "vp": round(vp, 4)})

    # 4) Full-table non-EA culture markers on east_asian rows
    for sid, w in list(by.items()):
        if (w.get("tradition") or "") not in ("east_asian", "east"):
            continue
        if w.get("qc_status") == "excluded":
            continue
        blob = " ".join(
            [
                w.get("artist") or "",
                w.get("title") or "",
                w.get("region") or "",
                w.get("label_basis") or "",
                w.get("source") or "",
            ]
        )
        m = NON_EA_RE.search(blob)
        if m:
            by[sid] = exclude(w, f"non_east_asian_object:{m.group(0).lower()}", tradition="other")
            log.append(
                {
                    "sample_id": sid,
                    "action": "exclude",
                    "reason": f"non_east_asian_object:{m.group(0).lower()}",
                    "match": m.group(0),
                }
            )

    out = [{k: by[r["sample_id"]].get(k, "") for k in fields} for r in rows]
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out)

    (PREP / "meta_corrections.json").write_text(json.dumps({"ts": utcnow(), "log": log}, indent=2), encoding="utf-8")
    md = [
        "# Metadata corrections (pre-run)",
        "",
        f"ts: {utcnow()}",
        f"changes: **{len(log)}**",
        "",
        "| sample_id | action | detail |",
        "|---|---|---|",
    ]
    for e in log:
        detail = {k: v for k, v in e.items() if k not in ("sample_id", "action")}
        md.append(f"| `{e['sample_id']}` | {e['action']} | {detail or ''} |")
    LOG.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(log)} corrections -> {LOG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
