#!/usr/bin/env python3
"""Apply v5 label corrections (user 2026-11-17): tradition/region fix, exclude non-art,
hybrid china_court, projection from metadata+geometry only, core without VLM projection.

Rewrites data/pictospace/works.csv and results/v5/label_agreement.md / REPORT QC section.
Optionally retries parse_ok=False votes once.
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

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.vp_check import convergence_score  # noqa: E402
from pictospace.label_and_qc import VOTE_PROMPT, parse_vote_json, apply_metadata_rules  # noqa: E402

CAND = ROOT / "data" / "pictospace" / "candidates.csv"
WORKS = ROOT / "data" / "pictospace" / "works.csv"
RAW = ROOT / "results" / "raw" / "v5" / "label_votes.jsonl"
EXCL_LOG = ROOT / "results" / "v5" / "exclusion_log.csv"
AGREE = ROOT / "results" / "v5" / "label_agreement.md"
TAX = yaml.safe_load((ROOT / "configs" / "pictospace_taxonomy.yaml").read_text(encoding="utf-8"))
ORIG_PS = ROOT / "data" / "pictospace" / "images" / "original"
ORIG_V3 = ROOT / "data" / "images" / "original"
VOTE_MODELS = list(TAX.get("vote_models") or [])
CALL_TIMEOUT_SEC = 90

NON_ART_RE = re.compile(
    r"\b(dagger|katar|vase|wardrobe|kast|furniture|ceramic|helmet|necklace|textile|"
    r"fragment|cup and stand|turban|armor|sword|blade|porcelain|earthenware)\b",
    re.I,
)

JP_ARTISTS = re.compile(
    r"Japanese|Japan\b|Utagawa|Okumura|Toyoharu|Hokuju|Hokusai|Harunobu|Kiyonaga|"
    r"Kuninaga|Masayoshi|Masanobu|Toyonobu|Hiroshige|Utamaro|Shiba|Kokkan|Denzen",
    re.I,
)
CN_ARTISTS = re.compile(
    r"Chinese|China\b|Yuan Jiang|Yuan Yao|Xia Yong|Wang Zhenpeng|Qiu Ying|Jiao Bingzhen|"
    r"Castiglione|Lang Shining|郎世宁|焦秉贞|袁江|袁耀|夏永|王振鹏|仇英|Qing court|Qingming",
    re.I,
)
KR_ARTISTS = re.compile(r"Korean|Korea\b", re.I)
NL_ARTISTS = re.compile(r"Dutch|Netherlands|Vermeer|Saenredam|de Hooch|Berckheyde|Rembrandt", re.I)
IT_ARTISTS = re.compile(
    r"Italian|Italy|Canaletto|Guardi|Bellotto|Piranesi|Duccio|Giotto|Lorenzetti|"
    r"Simone Martini|Cimabue|Piero|Tintoretto|Veronese|Fra Angelico|Angelico|"
    r"Masaccio|Uccello|Botticelli|Raphael|Michelangelo",
    re.I,
)
FR_ARTISTS = re.compile(r"French|France\b|Book of Hours", re.I)
DE_ARTISTS = re.compile(r"German|Germany|Schnorr|Probst|Dürer|Durer|Altdorfer", re.I)
DK_ARTISTS = re.compile(r"Danish|Denmark|Eckersberg", re.I)
US_ARTISTS = re.compile(r"American|United States|USA\b|Eakins", re.I)
ES_ARTISTS = re.compile(r"Spanish|Spain\b|Portuguese|Portugal|Velázquez|Velazquez", re.I)
BYZ_ARTISTS = re.compile(r"Byzantine|Rublev|Orthodox", re.I)
PERS_ARTISTS = re.compile(r"Persian|Iran|Nizami|Bihzad|Sultan Muhammad|Mughal|Shahname", re.I)

HYBRID_RE = re.compile(
    r"Castiglione|Lang Shining|郎世宁|Jiao Bingzhen|焦秉贞|xianfa|Yuanmingyuan|ymy_|"
    r"Qing court.*[Ww]estern|copperplate|乾隆|战图|Gengzhi|耕织",
    re.I,
)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def infer_tradition_region(artist: str, title: str, source: str, seed_region: str, seed_trad: str) -> tuple[str, str, bool, str]:
    blob = f"{artist} {title} {source}"
    hybrid = bool(HYBRID_RE.search(blob) or (seed_region == "china" and "linear" in (seed_trad or "") and HYBRID_RE.search(blob)))
    # more precise hybrid: Castiglione circle / gengzhi / yuanmingyuan
    if re.search(r"Castiglione|Lang Shining|郎世宁|Jiao Bingzhen|焦秉贞|Yuanmingyuan|ymy_|Gengzhi|耕织|Imperially Commissioned Illustrations", blob, re.I):
        hybrid = True

    if JP_ARTISTS.search(blob):
        return "east_asian", "japan", False, "artist_nationality_jp"
    if KR_ARTISTS.search(blob):
        return "east_asian", "korea", False, "artist_nationality_kr"
    if CN_ARTISTS.search(blob) or hybrid:
        region = "china_court_hybrid" if hybrid else "china"
        return "east_asian", region, hybrid, "artist_nationality_cn_or_hybrid"
    if PERS_ARTISTS.search(blob):
        return "other", "persia" if "Mughal" not in blob else "india_mughal", False, "artist_nationality_persia"
    if BYZ_ARTISTS.search(blob):
        return "western", "byzantine" if "Byzantine" in blob else "russia", False, "artist_byz"
    if NL_ARTISTS.search(blob):
        return "western", "netherlands", False, "artist_nl"
    if IT_ARTISTS.search(blob):
        return "western", "italy", False, "artist_it"
    if FR_ARTISTS.search(blob):
        return "western", "france", False, "artist_fr"
    if DE_ARTISTS.search(blob):
        return "western", "germany", False, "artist_de"
    if DK_ARTISTS.search(blob):
        return "western", "denmark", False, "artist_dk"
    if US_ARTISTS.search(blob):
        return "western", "usa", False, "artist_us"
    if ES_ARTISTS.search(blob):
        return "western", "iberia", False, "artist_iberia"

    # seed fallbacks
    trad = seed_trad or ""
    if trad in ("east", "east_asian"):
        trad = "east_asian"
    elif trad in ("west", "western"):
        trad = "western"
    region = seed_region or "unknown"
    if region == "china" and hybrid:
        region = "china_court_hybrid"
    if region in ("", "unknown") and trad == "western":
        # last-chance nationality paren in artist field
        m = re.search(r"\((American|German|Danish|Italian|French|Dutch|Spanish|Portuguese|English|British|Flemish)", artist or "", re.I)
        if m:
            nat = m.group(1).lower()
            region = {
                "american": "usa",
                "german": "germany",
                "danish": "denmark",
                "italian": "italy",
                "french": "france",
                "dutch": "netherlands",
                "spanish": "iberia",
                "portuguese": "iberia",
                "english": "britain",
                "british": "britain",
                "flemish": "netherlands",
            }.get(nat, "unknown")
            if region != "unknown":
                return "western", region, hybrid, "artist_nationality_paren"
    return trad or "unknown", region, hybrid, "seed_fallback"


def is_non_art(title: str, artist: str) -> bool:
    return bool(NON_ART_RE.search(title or "") or NON_ART_RE.search(artist or ""))


def load_votes() -> tuple[dict, dict]:
    votes = defaultdict(list)
    geos = {}
    if not RAW.exists():
        return votes, geos
    for line in RAW.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model") == "local_geometry":
            geos[r["sample_id"]] = r.get("parsed") or {}
        else:
            votes[r["sample_id"]].append(r)
    return votes, geos


def retry_parse_fails(limit: int = 80):
    """Retry parse_ok=False once with stricter prompt / higher max_tokens."""
    load_dotenv()
    votes, _ = load_votes()
    cands = {r["sample_id"]: r for r in csv.DictReader(CAND.open(encoding="utf-8"))}
    systems = TAX["fields"]["system"]["values"]
    clients = {m: OllamaCloud(model=m) for m in VOTE_MODELS}
    n = 0
    for sid, vlist in votes.items():
        if n >= limit:
            break
        row = cands.get(sid) or {}
        img = ORIG_PS / f"{sid}.png"
        if not img.exists():
            img = ORIG_V3 / f"{sid}.png"
        if not img.exists():
            continue
        title = (row.get("title") or sid).replace('"', "'")[:120]
        artist = (row.get("artist") or "unknown").replace('"', "'")[:80]
        prompt = (
            VOTE_PROMPT.format(title=title, artist=artist, systems=json.dumps(systems))
            + "\nOutput ONLY a single JSON object. No markdown, no prose."
        )
        for v in vlist:
            parsed = v.get("parsed") or {}
            if parsed.get("parse_ok"):
                continue
            if v.get("status") in ("timeout",) and v.get("error") == "force_skip_after_stall":
                continue
            model = v["model"]
            if model not in clients:
                continue
            try:
                with ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(
                        clients[model].chat_image,
                        img,
                        prompt,
                        temperature=0.0,
                        max_tokens=768,
                        think=False,
                        return_meta=True,
                    )
                    meta = fut.result(timeout=CALL_TIMEOUT_SEC)
                text = meta.get("text") if isinstance(meta, dict) else str(meta)
                status = meta.get("status") if isinstance(meta, dict) else "ok"
                err = ""
            except FuturesTimeout:
                text, status, err = "", "timeout", "retry_timeout"
            except Exception as e:  # noqa: BLE001
                text, status, err = "", "error", str(e)[:200]
            new_parsed = parse_vote_json(text)
            rec = {
                "sample_id": sid,
                "model": model,
                "raw_text": (text or "")[:1000],
                "parsed": new_parsed,
                "status": status if new_parsed.get("parse_ok") else (status or "parse_fail"),
                "error": err,
                "ts": utcnow(),
                "retry": True,
            }
            with RAW.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            print(f"retry {sid} {model} -> parse_ok={new_parsed.get('parse_ok')}", flush=True)
            if n >= limit:
                break
    print(f"retries written: {n}", flush=True)


def projection_from_meta_geo(meta_proj: str, geo: dict) -> tuple[str, str]:
    """Primary projection/system from metadata rules + geometry (not VLM)."""
    vp = geo.get("vp_score")
    try:
        vp = float(vp) if vp is not None and vp == vp else None
    except Exception:
        vp = None
    system = "unclear"
    if meta_proj == "linear":
        system = "linear_one_point"
        # weak geometry doesn't overturn metadata for primary label
        return "linear", system
    if meta_proj == "nonlinear":
        if vp is not None and vp >= 0.75:
            # geometry strongly linear vs nonlinear metadata → mixed flag but keep nonlinear primary
            return "nonlinear", "mixed"
        return "nonlinear", "oblique_parallel"
    return meta_proj or "mixed", "unclear"


def _cohen_kappa(a: list, b: list) -> float | None:
    """Cohen's kappa for two aligned categorical lists (None if undefined)."""
    n = len(a)
    if n == 0 or len(b) != n:
        return None
    labels = sorted(set(a) | set(b))
    if len(labels) < 2:
        # all identical → perfect agreement if same
        return 1.0 if a == b else 0.0
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        mat[idx[x]][idx[y]] += 1
    po = sum(mat[i][i] for i in range(len(labels))) / n
    row = [sum(mat[i][j] for j in range(len(labels))) / n for i in range(len(labels))]
    col = [sum(mat[i][j] for i in range(len(labels))) / n for j in range(len(labels))]
    pe = sum(r * c for r, c in zip(row, col))
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(po - 1) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def pairwise_mean_kappa(latest: dict, field: str, cast=None) -> tuple[float | None, int]:
    """Mean pairwise Cohen kappa across VLM models for a vote field. parse_ok only."""
    models = VOTE_MODELS
    # sid -> model -> value
    table: dict[str, dict[str, object]] = {}
    for sid, vlist in latest.items():
        for v in vlist:
            p = v.get("parsed") or {}
            if not p.get("parse_ok"):
                continue
            val = p.get(field)
            if cast:
                val = cast(val)
            if val in (None, "", "unclear"):
                continue
            table.setdefault(sid, {})[v["model"]] = val
    kappas = []
    n_pairs = 0
    for i, m1 in enumerate(models):
        for m2 in models[i + 1 :]:
            a, b = [], []
            for sid, by_m in table.items():
                if m1 in by_m and m2 in by_m:
                    a.append(by_m[m1])
                    b.append(by_m[m2])
            if len(a) < 5:
                continue
            k = _cohen_kappa(a, b)
            if k is not None:
                kappas.append(k)
                n_pairs += len(a)
    if not kappas:
        return None, 0
    return sum(kappas) / len(kappas), n_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry-parses", action="store_true")
    ap.add_argument("--retry-limit", type=int, default=60)
    args = ap.parse_args()
    if args.retry_parses:
        retry_parse_fails(args.retry_limit)

    votes, geos = load_votes()
    # prefer latest vote per (sid, model)
    latest = {}
    for sid, vlist in votes.items():
        by_m = {}
        for v in vlist:
            by_m[v["model"]] = v  # last wins in file order
        latest[sid] = list(by_m.values())

    cands = list(csv.DictReader(CAND.open(encoding="utf-8")))
    excl_rows = []
    works = []
    # for recognition table
    recog = defaultdict(lambda: {"n": 0, "vlm_linear": 0})

    for row in cands:
        sid = row["sample_id"]
        title = row.get("title") or ""
        artist = row.get("artist") or ""
        meta = apply_metadata_rules(row)
        trad, region, hybrid, region_src = infer_tradition_region(
            artist, title, row.get("source") or "", row.get("region_seed") or "", row.get("tradition") or meta.get("tradition_rule") or ""
        )
        # override meta tradition with inferred
        if trad in ("east_asian", "western", "other"):
            meta["tradition_rule"] = trad

        reason_excl = []
        if is_non_art(title, artist):
            reason_excl.append("non_painting_object")
        if region == "unknown" or trad in ("", "unknown"):
            # try one more from seed
            if (row.get("region_seed") or "") not in ("", "unknown"):
                region = row["region_seed"]
                region_src = "seed_region"
            else:
                reason_excl.append("region_or_tradition_unknown")

        geo = geos.get(sid) or {}
        if not geo:
            img = ORIG_PS / f"{sid}.png"
            if not img.exists():
                img = ORIG_V3 / f"{sid}.png"
            if img.exists():
                geo = convergence_score(img)

        proj, system = projection_from_meta_geo(meta.get("projection_rule") or row.get("projection_seed") or "", geo)

        # VLM votes (content QC only; system recorded but not for core)
        vlist = latest.get(sid) or []
        parsed = []
        missing_votes = 0
        for v in vlist:
            p = v.get("parsed") or {}
            if not p.get("parse_ok"):
                missing_votes += 1
                continue
            parsed.append(p)
        photo_n = sum(1 for p in parsed if p.get("is_artwork") is False)
        content_no = sum(1 for p in parsed if p.get("content_match") is False)
        spatial_no = sum(1 for p in parsed if p.get("has_spatial_structure") is False)
        # tradition vote conflict
        trad_votes = [p.get("tradition") for p in parsed if p.get("tradition") in ("east_asian", "western", "other")]
        trad_conflict = False
        if trad_votes and trad in ("east_asian", "western", "other"):
            maj = Counter(trad_votes).most_common(1)[0][0]
            # conflict if majority disagrees with inferred
            if maj != trad and Counter(trad_votes)[maj] >= 2:
                trad_conflict = True

        systems_v = [p.get("system") for p in parsed if p.get("system")]
        vlm_linear_n = sum(1 for s in systems_v if str(s).startswith("linear"))
        vlm_agree_linear = vlm_linear_n >= 2

        if photo_n >= 1:
            reason_excl.append("vlm_photograph")
        if content_no >= 2:
            reason_excl.append("vlm_content_mismatch")
        if spatial_no >= 2:
            reason_excl.append("vlm_no_spatial")

        if reason_excl:
            qc = "excluded"
            excl_rows.append({"sample_id": sid, "title": title[:80], "artist": artist[:60], "reasons": "|".join(reason_excl)})
        else:
            # core: metadata rule ok + VLM majority artwork/content/spatial + no tradition conflict
            meta_ok = bool(meta.get("projection_rule") in ("linear", "nonlinear") and meta.get("tradition_rule") in ("east_asian", "western", "other"))
            vlm_ok = photo_n == 0 and content_no == 0 and spatial_no <= 1 and len(parsed) >= 1
            if meta_ok and vlm_ok and not trad_conflict and region != "unknown":
                qc = "core"
            else:
                qc = "extended"

        # recognition rate on non-excluded metadata-linear works (a reported result)
        if qc != "excluded" and proj == "linear":
            key = (trad, region)
            recog[key]["n"] += 1
            if systems_v and vlm_linear_n >= max(1, (len(systems_v) + 1) // 2):
                recog[key]["vlm_linear"] += 1

        core_vlm_agree = qc == "core" and ((proj == "linear" and vlm_agree_linear) or proj != "linear")

        works.append(
            {
                "sample_id": sid,
                "artwork_id": row.get("artwork_id") or sid,
                "title": title,
                "artist": artist,
                "date": row.get("date") or "",
                "source": row.get("source") or "",
                "source_url": row.get("source_url") or "",
                "license": row.get("license") or "",
                "tradition": trad,
                "region": region,
                "hybrid": "yes" if hybrid else "no",
                "projection": proj,
                "system": system,
                "subject": meta.get("subject_rule") or row.get("subject_seed") or "architecture",
                "projection_source": "metadata_rule+geometry",
                "tradition_region_source": region_src,
                "rule_id": meta.get("rule_id") or "",
                "art_history_basis": meta.get("art_history_basis") or "",
                "vp_score_geo": geo.get("vp_score", ""),
                "n_segments_geo": geo.get("n_segments", ""),
                "photo_votes": photo_n,
                "content_no_votes": content_no,
                "spatial_no_votes": spatial_no,
                "missing_votes": missing_votes,
                "vlm_linear_votes": vlm_linear_n,
                "vlm_system_votes": ";".join(str(s) for s in systems_v),
                "tradition_vote_conflict": "yes" if trad_conflict else "no",
                "qc_status": qc,
                "core_vlm_agree": "yes" if core_vlm_agree else "no",
                "label_source": "metadata+geometry; VLM=QC_only",
                "edge_density": row.get("edge_density") or "",
            }
        )

    fields = list(works[0].keys())
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(works)

    with EXCL_LOG.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "title", "artist", "reasons"])
        w.writeheader()
        w.writerows(excl_rows)

    qc = Counter(r["qc_status"] for r in works)
    cells = Counter((r["tradition"], r["projection"]) for r in works if r["qc_status"] != "excluded")
    hybrid_n = sum(1 for r in works if r["hybrid"] == "yes" and r["qc_status"] != "excluded")

    lines = [
        "# Automatic QC summary (corrected rules)",
        "",
        f"- Works: {len(works)}",
        f"- QC: {dict(qc)}",
        f"- Excluded: {len(excl_rows)} (see exclusion_log.csv)",
        f"- Non-excluded cells: {dict(cells)}",
        f"- Hybrid (china_court_hybrid / flagged): {hybrid_n}",
        f"- core_vlm_agree yes: {sum(1 for r in works if r['core_vlm_agree']=='yes')}",
        "",
        "## Projection labeling policy",
        "- Primary projection/system = metadata rules + geometry only (VLM system vote NOT used for core).",
        "- Core = metadata OK + VLM says artwork/content/spatial OK + tradition vote not conflicting + region known.",
        "- Sensitivity subset `core_vlm_agree`: core ∩ (≥2/3 VLM system starts with linear when projection=linear).",
        "- Note: core_vlm_agree is conservative — tends to drop East Asian linear works VLMs fail to recognize.",
        "",
        "## VLM linear recognition of metadata-linear works (by tradition × region)",
        "",
        "| tradition | region | n_meta_linear | P(VLM majority linear) |",
        "|-----------|--------|--------------:|-----------------------:|",
    ]
    for (trad, region), d in sorted(recog.items()):
        rate = d["vlm_linear"] / d["n"] if d["n"] else float("nan")
        lines.append(f"| {trad} | {region} | {d['n']} | {rate:.3f} |")

    lines += [
        "",
        "## Exclusion reasons",
    ]
    reason_c = Counter()
    for r in excl_rows:
        for x in r["reasons"].split("|"):
            reason_c[x] += 1
    for k, v in reason_c.most_common():
        lines.append(f"- {k}: {v}")

    def _boolish(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
        return bool(v)

    kappa_fields = [
        ("is_artwork", _boolish),
        ("content_match", _boolish),
        ("has_spatial_structure", _boolish),
        ("tradition", lambda v: str(v).strip().lower() if v else None),
        ("system", lambda v: str(v).strip().lower() if v else None),
    ]
    lines += ["", "## Kappa (mean pairwise Cohen across VLM models; parse_ok votes only)"]
    for fname, caster in kappa_fields:
        k, n = pairwise_mean_kappa(latest, fname, cast=caster)
        note = ""
        if fname == "system":
            note = " (record only; not used for core)"
        if k is None:
            lines.append(f"- {fname}: n/a (insufficient paired votes){note}")
        else:
            lines.append(f"- {fname}: κ={k:.3f} (pair-observations≈{n}){note}")
    lines += [
        "",
        "- Primary projection labels come from metadata+geometry, not VLM system votes.",
        "- Rule vs geometry on linear/nonlinear: see vp_score_geo in works.csv.",
    ]
    AGREE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", WORKS, dict(qc), "excluded", len(excl_rows))
    print("wrote", AGREE)


if __name__ == "__main__":
    main()
