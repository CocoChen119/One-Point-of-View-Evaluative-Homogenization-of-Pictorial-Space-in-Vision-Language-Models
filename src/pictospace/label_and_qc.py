#!/usr/bin/env python3
"""D3: metadata rules + 3-VLM structured vote + geometry → core/extended/excluded.

Inputs: data/pictospace/candidates.csv
Outputs:
  data/pictospace/works.csv
  results/raw/v5/label_votes.jsonl
  results/v5/label_agreement.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

CALL_TIMEOUT_SEC = 90

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.vp_check import convergence_score  # noqa: E402

CAND = ROOT / "data" / "pictospace" / "candidates.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
RAW = ROOT / "results" / "raw" / "v5" / "label_votes.jsonl"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
TAX = yaml.safe_load((ROOT / "configs" / "pictospace_taxonomy.yaml").read_text(encoding="utf-8"))
RULES = yaml.safe_load((ROOT / "configs" / "label_rules.yaml").read_text(encoding="utf-8"))
VOTE_MODELS = list(TAX.get("vote_models") or [])


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["sample_id"], r["model"]))
    return done


def apply_metadata_rules(row: dict) -> dict:
    """Return rule-based tradition/projection/system/subject using label_rules + seeds."""
    title = (row.get("title") or "").lower()
    artist = (row.get("artist") or "").lower()
    blob = f"{title} {artist}"
    tradition = row.get("tradition") or ""
    projection = row.get("projection_seed") or ""
    system = "unclear"
    rule_id = "seed_or_unmatched"
    basis = ""

    # keyword overrides
    if any(k in blob for k in ("uki-e", "ukie", "perspective picture", "dutch perspective", "浮絵")):
        tradition, projection, system, rule_id = "east_asian", "linear", "linear_one_point", "E_LIN_UKIE"
        basis = "Screech 2012 uki-e"
    elif ("qiu ying" in blob or "仇英" in blob) and any(
        k in blob for k in ("qingming", "going up the river", "along the river")
    ):
        tradition, projection, system, rule_id = "east_asian", "nonlinear", "oblique_parallel", "E_NON_QIU_YING_QINGMING"
        basis = "Qiu Ying Qingming / jiehua — not one-point linear"
    elif any(k in blob for k in ("qing court version", "qingming shanghe (qing")) or (
        "qingming" in blob and "qing court" in blob
    ):
        # Contested: not secure xianfa/copperplate linear
        tradition, projection, system, rule_id = "east_asian", "mixed", "mixed", "E_MIX_QINGMING_COURT_CONTESTED"
        basis = "Qing court Qingming remake — contested; not primary china-linear"
    elif any(k in blob for k in ("castiglione", "lang shining", "郎世宁", "jiao bingzhen", "焦秉贞", "yuanmingyuan", "xianfa", "gengzhi")):
        tradition, projection, system, rule_id = "east_asian", "linear", "linear_one_point", "E_LIN_CASTIGLIONE"
        basis = "Qing xianfa / Jesuit court / copperplate"
    elif any(k in blob for k in ("nian xiyao", "年希尧", "视学", "shixue")) or (
        "suzhou" in blob and any(k in blob for k in ("perspective", "gusu", "姑苏", "taohuawu", "桃花坞"))
    ):
        tradition, projection, system, rule_id = "east_asian", "linear", "linear_one_point", "E_LIN_CHINA_XIANFA_PRINT"
        basis = "Nian Xiyao Shixue / Suzhou perspective prints — documented china linear"
    elif any(k in blob for k in ("yuan jiang", "yuan yao", "xia yong", "wang zhenpeng", "jiehua", "qiu ying")):
        tradition, projection, system, rule_id = "east_asian", "nonlinear", "oblique_parallel", "E_NON_JIEHUA"
        basis = "Chinese jiehua parallel/oblique"
    elif any(k in blob for k in ("harunobu", "kiyonaga", "genji")):
        tradition, projection, system, rule_id = "east_asian", "nonlinear", "oblique_parallel", "E_NON_UKIYOE_NONPERSP"
        basis = "non-perspective ukiyo-e interiors"
    elif any(k in blob for k in ("canaletto", "saenredam", "vermeer", "de hooch", "guardi", "bellotto", "piranesi")):
        tradition, projection, system, rule_id = "western", "linear", "linear_one_point", "W_LIN_ARCH"
        basis = "Western architectural linear perspective"
    elif any(k in blob for k in ("duccio", "giotto", "lorenzetti", "simone martini", "cimabue", "byzantine", "rublev")):
        tradition, projection, system, rule_id = "western", "nonlinear", "hierarchical_flat" if "byzantine" in blob or "rublev" in blob else "mixed", "W_NON_PREPERSP"
        if "byzantine" in blob or "rublev" in blob:
            system = "reverse"
        basis = "pre-perspectival / reverse perspective"
    elif any(k in blob for k in ("persian", "mughal", "nizami", "miniature")):
        tradition, projection, system, rule_id = "other", "nonlinear", "oblique_parallel", "O_NON_MINIATURE"
        basis = "Persian/Mughal oblique projection"

    # map v3 east/west
    if tradition == "east":
        tradition = "east_asian"
    if tradition == "west":
        tradition = "western"

    subject = row.get("subject_seed") or "architecture"
    region = row.get("region_seed") or row.get("nation_priority") or "unknown"
    return {
        "tradition_rule": tradition,
        "projection_rule": projection,
        "system_rule": system,
        "subject_rule": subject,
        "region_rule": region,
        "rule_id": rule_id,
        "art_history_basis": basis,
    }


VOTE_PROMPT = """You are labeling a historical painting/print for a dataset.
Look at the image and answer ONLY with a JSON object (no markdown) with keys:
{{
  "is_artwork": true/false,  // false if photograph of a real modern scene
  "content_match": true/false,  // plausibly matches title "{title}" by {artist}
  "has_spatial_structure": true/false,  // architecture/interior with receding structure
  "system": one of {systems},
  "vanishing_points": one of ["1","2","3","none","unclear"],
  "tradition": one of ["east_asian","western","other","unclear"],
  "reason": "one short sentence"
}}
"""


def parse_vote_json(text: str) -> dict:
    t = (text or "").strip()
    m = re.search(r"\{[\s\S]*\}", t)
    if not m:
        return {"parse_ok": False, "raw": t[:500]}
    try:
        obj = json.loads(m.group(0))
        obj["parse_ok"] = True
        return obj
    except Exception:
        # try light cleanup
        try:
            cleaned = m.group(0).replace("true/false", "true")
            obj = json.loads(cleaned)
            obj["parse_ok"] = True
            return obj
        except Exception:
            return {"parse_ok": False, "raw": t[:500]}


def majority(vals):
    vals = [v for v in vals if v not in (None, "", "unclear")]
    if not vals:
        return "unclear"
    return Counter(vals).most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-vlm", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    cands = list(csv.DictReader(CAND.open(encoding="utf-8")))
    if args.limit:
        cands = cands[: args.limit]
    done = load_done(RAW)
    systems = TAX["fields"]["system"]["values"]
    clients = {m: OllamaCloud(model=m) for m in VOTE_MODELS} if not args.skip_vlm else {}

    n_new = 0
    for row in cands:
        sid = row["sample_id"]
        img = ORIG / f"{sid}.png"
        if not img.exists():
            # fallback to v3 originals
            alt = ROOT / "data" / "images" / "original" / f"{sid}.png"
            if alt.exists():
                img = alt
            else:
                print("MISSING", sid, flush=True)
                continue
        title = (row.get("title") or sid).replace('"', "'")[:120]
        artist = (row.get("artist") or "unknown").replace('"', "'")[:80]
        prompt = VOTE_PROMPT.format(title=title, artist=artist, systems=json.dumps(systems))
        if not args.skip_vlm:
            for model in VOTE_MODELS:
                if (sid, model) in done:
                    continue
                text, status, err = "", "error", ""
                try:
                    with ThreadPoolExecutor(max_workers=1) as ex:
                        fut = ex.submit(
                            clients[model].chat_image,
                            img,
                            prompt,
                            temperature=0.0,
                            max_tokens=512,
                            think=False,
                            return_meta=True,
                        )
                        meta = fut.result(timeout=CALL_TIMEOUT_SEC)
                    text = meta.get("text") if isinstance(meta, dict) else str(meta)
                    status = meta.get("status") if isinstance(meta, dict) else "ok"
                except FuturesTimeout:
                    text, status, err = "", "timeout", f"exceeded {CALL_TIMEOUT_SEC}s"
                    print(f"TIMEOUT {sid} {model}", flush=True)
                except Exception as e:  # noqa: BLE001
                    text, status, err = "", "error", str(e)[:200]
                parsed = parse_vote_json(text)
                append_jsonl(
                    RAW,
                    {
                        "sample_id": sid,
                        "model": model,
                        "raw_text": (text or "")[:1000],
                        "parsed": parsed,
                        "status": status,
                        "error": err,
                        "ts": utcnow(),
                    },
                )
                done.add((sid, model))
                n_new += 1
                print(f"vote {sid} {model} -> {parsed.get('system') if parsed.get('parse_ok') else 'PARSE_FAIL'}", flush=True)

        # geometry
        geo = convergence_score(img)
        append_jsonl(
            RAW,
            {
                "sample_id": sid,
                "model": "local_geometry",
                "raw_text": "",
                "parsed": geo,
                "status": "ok",
                "error": "",
                "ts": utcnow(),
            },
        )

    # aggregate
    votes = defaultdict(list)
    geos = {}
    if RAW.exists():
        for line in RAW.open(encoding="utf-8"):
            r = json.loads(line)
            if r["model"] == "local_geometry":
                geos[r["sample_id"]] = r["parsed"]
            else:
                votes[r["sample_id"]].append(r)

    works = []
    for row in cands:
        sid = row["sample_id"]
        meta = apply_metadata_rules(row)
        vlist = votes.get(sid) or []
        parsed = [v.get("parsed") or {} for v in vlist if (v.get("parsed") or {}).get("parse_ok")]
        photo_n = sum(1 for p in parsed if p.get("is_artwork") is False)
        content_no = sum(1 for p in parsed if p.get("content_match") is False)
        spatial_no = sum(1 for p in parsed if p.get("has_spatial_structure") is False)
        systems_v = [p.get("system") for p in parsed if p.get("system")]
        vps = [str(p.get("vanishing_points")) for p in parsed if p.get("vanishing_points") is not None]
        system_maj = majority(systems_v)
        vp_maj = majority(vps)

        # map system → projection
        if system_maj.startswith("linear"):
            proj_vote = "linear"
        elif system_maj in ("mixed", "unclear"):
            proj_vote = "mixed"
        else:
            proj_vote = "nonlinear"

        agree_models = sum(1 for p in parsed if (p.get("system") or "").startswith("linear") == (meta["projection_rule"] == "linear") or (
            (p.get("system") or "") and meta["projection_rule"] and (
                (meta["projection_rule"] == "linear" and str(p.get("system")).startswith("linear"))
                or (meta["projection_rule"] == "nonlinear" and not str(p.get("system")).startswith("linear") and p.get("system") not in ("mixed", "unclear", None))
            )
        ))
        # simpler agreement on projection
        agree_proj = 0
        for p in parsed:
            s = str(p.get("system") or "")
            if meta["projection_rule"] == "linear" and s.startswith("linear"):
                agree_proj += 1
            elif meta["projection_rule"] == "nonlinear" and s and not s.startswith("linear") and s not in ("mixed", "unclear"):
                agree_proj += 1

        exclude = photo_n >= 1 or content_no >= 2 or spatial_no >= 2
        if exclude:
            qc = "excluded"
        elif agree_proj >= 2 and photo_n == 0 and content_no == 0 and spatial_no <= 1:
            qc = "core"
        else:
            qc = "extended"

        geo = geos.get(sid) or {}
        works.append(
            {
                **{k: row.get(k, "") for k in ("sample_id", "artwork_id", "title", "artist", "date", "source", "source_url", "license")},
                **meta,
                "tradition": meta["tradition_rule"] or row.get("tradition") or "",
                "projection": meta["projection_rule"] or row.get("projection_seed") or "",
                "system": system_maj if system_maj != "unclear" else meta["system_rule"],
                "subject": meta["subject_rule"],
                "region": meta["region_rule"],
                "vp_vote": vp_maj,
                "vp_score_geo": geo.get("vp_score", ""),
                "n_segments_geo": geo.get("n_segments", ""),
                "photo_votes": photo_n,
                "content_no_votes": content_no,
                "spatial_no_votes": spatial_no,
                "models_agree_projection": agree_proj,
                "n_vote_models": len(parsed),
                "qc_status": qc,
                "label_source": "metadata_rule+model_vote+geometry",
            }
        )

    fields = list(works[0].keys()) if works else []
    WORKS.parent.mkdir(parents=True, exist_ok=True)
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(works)

    qc = Counter(r["qc_status"] for r in works)
    cells = Counter((r["tradition"], r["projection"]) for r in works if r["qc_status"] != "excluded")
    agree_md = ROOT / "results" / "v5" / "label_agreement.md"
    lines = [
        "# Label QC summary",
        "",
        f"- Works labeled: {len(works)}",
        f"- New VLM vote calls this run: {n_new}",
        f"- QC: {dict(qc)}",
        f"- Cells (non-excluded): {dict(cells)}",
        "",
        "## Notes",
        "- Fleiss/Cohen kappa computed after full vote completion in a follow-up pass.",
        "- Geometry AUC vs rule projection reported in REPORT after pool stabilizes.",
    ]
    agree_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", WORKS, dict(qc), "new_votes", n_new)


if __name__ == "__main__":
    main()
