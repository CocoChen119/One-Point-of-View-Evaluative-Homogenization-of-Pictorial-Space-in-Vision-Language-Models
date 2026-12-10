#!/usr/bin/env python3
"""Museum-API metadata audit + corrections for works.csv.

Uses cached AIC / Cleveland / Met fields (results/v5/prep/museum_api_cache.json):
  - tradition from culture / place_of_origin / artist nationality
  - Islamic/Persian/Mughal/Ottoman → other
  - non-painting object types → excluded (paper QC)
  - region from artist nationality / culture

Does not modify pairs.csv or experimental result files.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKS = ROOT / "data" / "pictospace" / "works.csv"
PAIRS = ROOT / "data" / "pictospace" / "pairs.csv"
CACHE = ROOT / "results" / "v5" / "prep" / "museum_api_cache.json"
PREP = ROOT / "results" / "v5" / "prep"
REPORT = PREP / "museum_meta_audit.md"
LOG_JSON = PREP / "museum_meta_audit.json"

# Hard non-pictorial museum types (taxonomy: exclude non_painting_object_keywords)
NON_PICTORIAL_TYPE = re.compile(
    r"\b("
    r"Photograph|Sculpture|Ceramic|Ceramics|Furniture|Arms and Armor|Jewelry|"
    r"Musical Instrument|Vessels|Coins|Glass|Ivory|Glyptic|Metalwork|Textile|"
    r"Installation|Decorative Arts|Religious/Ritual Object|Architectural fragment|"
    r"Miniature room|Calligraphy"
    r")\b",
    re.I,
)

# Pictorial types we keep even when medium mentions ceramic glaze etc. on a painting
PICTORIAL_TYPE = re.compile(
    r"^(Painting|Paintings|Print|Prints|Drawing|Drawing and Watercolor|"
    r"Architectural Drawing|Manuscript|Bound Volume|Book)$",
    re.I,
)

OTHER_CULT = re.compile(
    r"\b(Islam|Islamic|Persian|Persia|Iran|Iranian|Mughal|Ottoman|Turkish|"
    r"Safavid|Timurid|Qajar|Arabic|Arab\b|Mughal)\b",
    re.I,
)
# India alone is weak (can appear in European titles); prefer Mughal / Indian artist / Islamic dept
INDIA_CULT = re.compile(r"\b(Mughal|India\b|Indian)\b", re.I)
EAST_CULT = re.compile(
    r"\b(Chin(a|ese)|Japan(ese)?|Korea(n)?|Joseon|Qing\b|Ming\b|Yuan dynasty|"
    r"Edo\b|Meiji|Ryukyu|Tang\b|Song\b)\b",
    re.I,
)
WEST_CULT = re.compile(
    r"\b(France|French|Italy|Italian|Dutch|Netherland|Flemish|German|Germany|"
    r"America(n)?|British|English|England|Spain|Spanish|Byzantin|Russia(n)?|"
    r"Denmark|Danish|Austria(n)?|Belgium|Belgian|Swiss|Portugal|Portuguese|"
    r"Sweden|Swedish|Norway|Norwegian|Bohemia|Czech|Scotland|Scottish|Ireland|Irish|"
    r"Cretan|Crete|Venice|Venetian|Europe|European)\b",
    re.I,
)
BYZ_CULT = re.compile(
    r"\b(Byzantin|Orthodox|Cretan|Crete|Icon\b|Constantinople|Candia|Heraklion)\b",
    re.I,
)
HYBRID_ARTIST = re.compile(
    r"Castiglione|Lang Shining|郎世宁|Jiao Bingzhen|焦秉贞",
    re.I,
)
NAT_TOKEN = re.compile(
    r"\b(French|Dutch|Flemish|Italian|German|Spanish|British|English|American|"
    r"Austrian|Belgian|Swiss|Portuguese|Danish|Russian|Chinese|Japanese|Korean|"
    r"Persian|Iranian|Indian|Turkish|Bohemian|Scottish|Irish|Netherlandish|"
    r"Cretan|Byzantine)\b",
    re.I,
)

NAT_TO_REGION = {
    "french": "france",
    "france": "france",
    "italian": "italy",
    "italy": "italy",
    "dutch": "netherlands",
    "netherlands": "netherlands",
    "netherlandish": "netherlands",
    "flemish": "netherlands",
    "german": "germany",
    "germany": "germany",
    "american": "usa",
    "united states": "usa",
    "british": "britain",
    "english": "britain",
    "england": "britain",
    "spanish": "iberia",
    "spain": "iberia",
    "portuguese": "iberia",
    "portugal": "iberia",
    "danish": "denmark",
    "denmark": "denmark",
    "russian": "russia",
    "russia": "russia",
    "byzantine": "byzantine",
    "chinese": "china",
    "china": "china",
    "japanese": "japan",
    "japan": "japan",
    "korean": "korea",
    "korea": "korea",
    "persian": "persia",
    "iranian": "persia",
    "iran": "persia",
    "mughal": "india_mughal",
    "indian": "india_mughal",
    "india": "india_mughal",
    "ottoman": "ottoman",
    "turkish": "ottoman",
    "turkey": "ottoman",
    "islamic": "persia",
    "cretan": "byzantine",
    "byzantine": "byzantine",
    "bohemian": "other_europe",
    "bohemia": "other_europe",
    "czech": "other_europe",
}


def nationality_from_artist(artist: str) -> str | None:
    """Parse nationality from museum-style artist strings.

    Handles both ``Name (French, 1840–1926)`` and ``Name\\nItalian, 1712-1793``.
    """
    if not artist:
        return None
    paren = re.search(
        r"\((?:[^)]*?\b)?(French|Dutch|Flemish|Italian|German|Spanish|British|English|"
        r"American|Austrian|Belgian|Swiss|Portuguese|Danish|Russian|Chinese|Japanese|"
        r"Korean|Persian|Iranian|Indian|Turkish|Bohemian|Czech|Scottish|Irish|Netherlandish|"
        r"Cretan|Byzantine)\b",
        artist,
        re.I,
    )
    if paren:
        return paren.group(1).lower()
    # line / comma form: "Italian, 1712-1793"
    line = re.search(
        r"(?m)(?:^|\n)\s*(French|Dutch|Flemish|Italian|German|Spanish|British|English|"
        r"American|Austrian|Belgian|Swiss|Portuguese|Danish|Russian|Chinese|Japanese|"
        r"Korean|Persian|Iranian|Indian|Turkish|Bohemian|Czech|Scottish|Irish|Netherlandish|"
        r"Cretan|Byzantine)\s*,",
        artist,
        re.I,
    )
    if line:
        return line.group(1).lower()
    bare = re.search(r"^(Japan|China|Korea|Persia)\b", artist.strip(), re.I)
    if bare:
        return bare.group(1).lower()
    return None


def region_from_nat(nat: str | None) -> str | None:
    if not nat:
        return None
    return NAT_TO_REGION.get(nat.lower())


def tradition_from_nat(nat: str | None) -> str | None:
    if not nat:
        return None
    n = nat.lower()
    if n in ("chinese", "china", "japanese", "japan", "korean", "korea"):
        return "east_asian"
    if n in ("persian", "iranian", "iran", "indian", "india", "turkish", "ottoman"):
        return "other"
    if n in ("cretan", "byzantine"):
        return "western"
    return "western"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def museum_meta(sid: str, cache: dict) -> dict | None:
    if sid.startswith("aic_"):
        o = cache["aic"].get(sid.split("_", 1)[1])
        if not o:
            return None
        return {
            "type": o.get("artwork_type_title") or "",
            "class": o.get("classification_title") or "",
            "classes": " ".join(o.get("classification_titles") or []),
            "medium": o.get("medium_display") or "",
            "dept": o.get("department_title") or "",
            "place": o.get("place_of_origin") or "",
            "artist": o.get("artist_display") or "",
            "culture_blob": " ".join(
                filter(
                    None,
                    [
                        o.get("place_of_origin") or "",
                        o.get("style_title") or "",
                        " ".join(o.get("classification_titles") or []),
                        o.get("department_title") or "",
                    ],
                )
            ),
            "source": "aic",
        }
    if sid.startswith("cleveland_"):
        o = cache["cleveland"].get(sid.split("_", 1)[1])
        if not o:
            return None
        cult = o.get("culture") or []
        if not isinstance(cult, list):
            cult = [str(cult)]
        creators = o.get("creators") or []
        artist = ""
        if creators and isinstance(creators[0], dict):
            artist = creators[0].get("description") or ""
        return {
            "type": o.get("type") or "",
            "class": "",
            "classes": "",
            "medium": o.get("technique") or "",
            "dept": o.get("department") or "",
            "place": ", ".join(cult),
            "artist": artist,
            "culture_blob": " ".join(cult + [o.get("department") or ""]),
            "source": "cleveland",
        }
    if sid.startswith("met_"):
        o = cache["met"].get(sid.split("_", 1)[1])
        if not o:
            return None
        return {
            "type": o.get("classification") or o.get("objectName") or "",
            "class": o.get("objectName") or "",
            "classes": "",
            "medium": o.get("medium") or "",
            "dept": o.get("department") or "",
            "place": " ".join(
                filter(None, [o.get("culture") or "", o.get("country") or "", o.get("artistNationality") or ""])
            ),
            "artist": o.get("artistDisplayName") or "",
            "culture_blob": " ".join(
                filter(
                    None,
                    [
                        o.get("culture") or "",
                        o.get("country") or "",
                        o.get("artistNationality") or "",
                        o.get("artistDisplayBio") or "",
                        o.get("department") or "",
                    ],
                )
            ),
            "source": "met",
        }
    return None


def is_non_pictorial(m: dict, title: str) -> tuple[bool, str]:
    """Return (exclude?, reason_detail)."""
    t = (m.get("type") or "").strip()
    blob = " | ".join(
        [t, m.get("class") or "", m.get("classes") or "", m.get("medium") or "", m.get("dept") or "", title or ""]
    )
    # Qur'an / pure text manuscript leaves (no pictorial space)
    if re.search(r"\bQur'?an\b|Calligraphy:\s*Preface|manuscript text", title or "", re.I) and not re.search(
        r"\b(palace|landscape|garden|city|battle|reception|illustration|miniature scene)\b",
        title or "",
        re.I,
    ):
        if t in ("Manuscript", "Calligraphy", "Bound Volume", "Book", "") or re.search(r"Calligraphy", t, re.I):
            return True, "manuscript_text"
    # Keep clear pictorial types
    if t and PICTORIAL_TYPE.match(t):
        if re.search(r"\bphotograph\b", blob, re.I) and not re.search(r"\bpainting|print|drawing\b", t, re.I):
            return True, f"photograph:{t}"
        return False, ""
    if NON_PICTORIAL_TYPE.search(t):
        return True, f"object_type:{t}"
    if re.search(
        r"\b(photograph|sculpture|statue|mirror|textile|ceramic|porcelain|vase|"
        r"necklace|helmet|armor|coin|medal|furniture|dagger|katar)\b",
        blob,
        re.I,
    ) and not re.search(
        r"\b(painting|print|drawing|woodblock|etching|engraving|watercolor|gouache|oil on)\b",
        blob,
        re.I,
    ):
        hit = re.search(
            r"\b(photograph|sculpture|statue|mirror|textile|ceramic|porcelain|vase|"
            r"necklace|helmet|armor|coin|medal|furniture|dagger|katar)\b",
            blob,
            re.I,
        )
        return True, f"object_keyword:{(hit.group(0) if hit else 'unknown').lower()}"
    return False, ""


def infer_tradition_region(artist: str, title: str, m: dict | None, cur_region: str) -> tuple[str | None, str | None, str]:
    """Return (tradition or None, region or None, evidence). None = no change proposed."""
    artist = artist or ""
    title = title or ""
    museum_artist = (m or {}).get("artist") or ""
    cult = (m or {}).get("culture_blob") or ""
    place = (m or {}).get("place") or ""
    dept = (m or {}).get("dept") or ""
    # Prefer artist nationality; use museum artist string (often richer) then CSV artist
    nat = nationality_from_artist(museum_artist) or nationality_from_artist(artist)
    if HYBRID_ARTIST.search(artist) or HYBRID_ARTIST.search(title) or HYBRID_ARTIST.search(museum_artist):
        return "east_asian", "china_court_hybrid", "qing_court_hybrid_artist"

    if nat:
        trad = tradition_from_nat(nat)
        reg = region_from_nat(nat)
        return trad, reg, f"artist_nationality:{nat}"

    blob = f"{title} {cult} {place} {dept}"

    # Byzantine / Orthodox icons before Islamic/Turkey string matches
    if BYZ_CULT.search(blob) or BYZ_CULT.search(title):
        return "western", "byzantine", "museum_culture_byzantine"

    # Islamic dept
    if re.search(r"\bIslamic Art\b|\bIslamic\b", dept, re.I):
        if re.search(r"Mughal|India", blob, re.I):
            return "other", "india_mughal", "museum_dept_islamic_india"
        if re.search(r"Ottoman|Turkish|Turkey", blob, re.I):
            return "other", "ottoman", "museum_dept_islamic_ottoman"
        return "other", "persia", "museum_dept_islamic"
    if re.search(r"Indian and Southeast Asian", dept, re.I):
        return "other", "india_mughal", "museum_dept_india"

    has_other = bool(OTHER_CULT.search(blob))
    has_india = bool(INDIA_CULT.search(blob))
    has_east = bool(EAST_CULT.search(blob))
    # place_of_origin alone for west (avoid matching "European painting" class fluff for region)
    place_west = bool(WEST_CULT.search(place or ""))

    if (has_other or has_india) and not has_east:
        if has_india or re.search(r"Mughal", blob, re.I):
            return "other", "india_mughal", "museum_culture_other"
        if re.search(r"Ottoman|Turkish", blob, re.I):
            return "other", "ottoman", "museum_culture_other"
        return "other", "persia", "museum_culture_other"

    if has_east and not place_west:
        if re.search(r"Japan", blob, re.I):
            return "east_asian", "japan", "museum_culture_east"
        if re.search(r"Korea|Joseon", blob, re.I):
            return "east_asian", "korea", "museum_culture_east"
        return "east_asian", "china", "museum_culture_east"

    if place_west:
        for key, reg in [
            (r"Byzantin", "byzantine"),
            (r"Russia", "russia"),
            (r"France|French", "france"),
            (r"Italy|Italian|Venice|Venetian", "italy"),
            (r"Dutch|Netherland|Flemish", "netherlands"),
            (r"German", "germany"),
            (r"America", "usa"),
            (r"British|English|England", "britain"),
            (r"Spain|Spanish|Portugal", "iberia"),
            (r"Denmark|Danish", "denmark"),
        ]:
            if re.search(key, place, re.I):
                return "western", reg, "museum_place_west"
        return "western", None, "museum_place_west"

    return None, None, ""


def apply_corrections(dry_run: bool = False) -> dict:
    PREP.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    fields = list(rows[0].keys())
    for col in ("exclusion_reason", "tradition_region_source", "label_basis"):
        if col not in fields:
            fields.append(col)

    # snapshot before
    before = {
        "n_final": sum(1 for r in rows if r["qc_status"] in ("core", "extended")),
        "n_excluded": sum(1 for r in rows if r["qc_status"] == "excluded"),
        "cells": {
            f"{t}|{p}": n
            for (t, p), n in Counter(
                (r["tradition"], r["projection"]) for r in rows if r["qc_status"] in ("core", "extended")
            ).items()
        },
        "trad": dict(Counter(r["tradition"] for r in rows if r["qc_status"] in ("core", "extended"))),
        "artists": len({r["artist"] for r in rows if r["qc_status"] in ("core", "extended") and r.get("artist")}),
        "designs": len({r["design_id"] for r in rows if r["qc_status"] in ("core", "extended") and r.get("design_id")}),
        "regions": sorted(
            {r["region"] for r in rows if r["qc_status"] in ("core", "extended") and r.get("region") and r["region"] != "unknown"}
        ),
    }

    changes: list[dict] = []
    out_rows = []

    for r in rows:
        w = dict(r)
        sid = w["sample_id"]
        m = museum_meta(sid, cache)
        artist = w.get("artist") or ((m or {}).get("artist") or "")
        title = w.get("title") or ""
        old = {
            "tradition": w.get("tradition") or "",
            "region": w.get("region") or "",
            "qc_status": w.get("qc_status") or "",
            "exclusion_reason": w.get("exclusion_reason") or "",
        }

        # --- non-pictorial exclusion (apply to core/extended; also fix labels on already excluded) ---
        non_pic = False
        non_pic_detail = ""
        if m:
            non_pic, non_pic_detail = is_non_pictorial(m, title)
        # wm photograph title
        if not non_pic and re.search(r"\bphotograph\b", title, re.I) and not re.search(r"\bpainting|print|drawing\b", title, re.I):
            non_pic, non_pic_detail = True, "title_photograph"

        # --- tradition / region inference ---
        trad_i, reg_i, evid = infer_tradition_region(artist, title, m, w.get("region") or "")

        chg = {"sample_id": sid, "actions": []}

        # Fix tradition if inferred and differs
        if trad_i and trad_i != w.get("tradition"):
            # Special: keep china_court_hybrid east_asian
            w["tradition"] = trad_i
            chg["actions"].append({"field": "tradition", "from": old["tradition"], "to": trad_i, "evidence": evid})
            src = w.get("tradition_region_source") or ""
            tag = f"museum_api:{evid}"
            if tag not in src:
                w["tradition_region_source"] = (src + "|" + tag).strip("|")

        # Fix region if inferred
        if reg_i and reg_i != w.get("region"):
            # Don't overwrite china_court_hybrid with china unless tradition change forced it
            if w.get("region") == "china_court_hybrid" and reg_i == "china" and HYBRID_ARTIST.search(artist):
                pass
            else:
                w["region"] = reg_i
                chg["actions"].append({"field": "region", "from": old["region"], "to": reg_i, "evidence": evid})
                src = w.get("tradition_region_source") or ""
                tag = f"museum_api_region:{evid}"
                if tag not in src:
                    w["tradition_region_source"] = (src + "|" + tag).strip("|")

        # Restore prior "metadata mismatch" exclusions when labels are now fixed to western painting
        if (
            old["qc_status"] == "excluded"
            and "metadata mismatch (Western painting labelled East Asian)" in (old["exclusion_reason"] or "")
            and not non_pic
            and (w.get("tradition") == "western")
        ):
            w["qc_status"] = "extended"
            w["exclusion_reason"] = ""
            chg["actions"].append(
                {
                    "field": "qc_status",
                    "from": "excluded",
                    "to": "extended",
                    "evidence": "restored_after_label_fix",
                }
            )

        # Exclude non-pictorial among currently active OR newly restored
        if non_pic and w.get("qc_status") in ("core", "extended"):
            reason = f"non_painting_object:{non_pic_detail}"
            w["qc_status"] = "excluded"
            w["exclusion_reason"] = reason
            chg["actions"].append(
                {
                    "field": "qc_status",
                    "from": old["qc_status"] if old["qc_status"] != "excluded" else w.get("qc_status"),
                    "to": "excluded",
                    "evidence": reason,
                }
            )
        elif non_pic and w.get("qc_status") == "excluded":
            # annotate reason if empty / generic
            if not (w.get("exclusion_reason") or "").strip() or w.get("exclusion_reason") == "qc_vote_exclude":
                # don't overwrite rich reasons; only fill empty
                if not (w.get("exclusion_reason") or "").strip():
                    w["exclusion_reason"] = f"non_painting_object:{non_pic_detail}"
                    chg["actions"].append({"field": "exclusion_reason", "to": w["exclusion_reason"], "evidence": "annotate"})

        if chg["actions"]:
            chg["title"] = (title or "")[:80]
            chg["artist"] = (artist or "")[:60]
            chg["museum_type"] = (m or {}).get("type") or ""
            chg["museum_place"] = (m or {}).get("place") or ""
            chg["old"] = old
            chg["new"] = {
                "tradition": w.get("tradition"),
                "region": w.get("region"),
                "qc_status": w.get("qc_status"),
                "exclusion_reason": w.get("exclusion_reason"),
            }
            changes.append(chg)

        out_rows.append({k: w.get(k, "") for k in fields})

    after_rows = out_rows
    after = {
        "n_final": sum(1 for r in after_rows if r["qc_status"] in ("core", "extended")),
        "n_excluded": sum(1 for r in after_rows if r["qc_status"] == "excluded"),
        "cells": {
            f"{t}|{p}": n
            for (t, p), n in Counter(
                (r["tradition"], r["projection"]) for r in after_rows if r["qc_status"] in ("core", "extended")
            ).items()
        },
        "trad": dict(Counter(r["tradition"] for r in after_rows if r["qc_status"] in ("core", "extended"))),
        "artists": len({r["artist"] for r in after_rows if r["qc_status"] in ("core", "extended") and r.get("artist")}),
        "designs": len({r["design_id"] for r in after_rows if r["qc_status"] in ("core", "extended") and r.get("design_id")}),
        "regions": sorted(
            {
                r["region"]
                for r in after_rows
                if r["qc_status"] in ("core", "extended") and r.get("region") and r["region"] != "unknown"
            }
        ),
    }

    # pairs / results impact: which changed sids appear in pairs
    pair_ids = set()
    for p in csv.DictReader(PAIRS.open(encoding="utf-8")):
        pair_ids.add(p["left_id"])
        pair_ids.add(p["right_id"])
    changed_ids = {c["sample_id"] for c in changes}
    in_pairs = sorted(changed_ids & pair_ids)
    # newly excluded that were in pairs
    newly_excl_in_pairs = []
    for c in changes:
        if any(a.get("to") == "excluded" and a.get("field") == "qc_status" for a in c["actions"]):
            if c["sample_id"] in pair_ids:
                newly_excl_in_pairs.append(c["sample_id"])

    summary = {
        "ts": utcnow(),
        "n_changes": len(changes),
        "before": before,
        "after": after,
        "changed_in_pairs": in_pairs,
        "newly_excluded_in_pairs": newly_excl_in_pairs,
        "changes": changes,
    }

    if not dry_run:
        bak = WORKS.with_suffix(f".csv.bak_museum_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(WORKS, bak)
        summary["backup"] = str(bak)
        with WORKS.open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(out_rows)

    # markdown report
    lines = [
        "# Museum metadata audit",
        "",
        f"ts: {summary['ts']}",
        f"changes: **{len(changes)}**",
        f"backup: `{summary.get('backup', '(dry-run)')}`",
        "",
        "## Stats old → new",
        "",
        f"| metric | old | new |",
        f"|---|---:|---:|",
        f"| final (core+extended) | {before['n_final']} | {after['n_final']} |",
        f"| designs | {before['designs']} | {after['designs']} |",
        f"| artists | {before['artists']} | {after['artists']} |",
        f"| regions (excl. unknown) | {len(before['regions'])} | {len(after['regions'])} |",
        f"| QC excluded | {before['n_excluded']} | {after['n_excluded']} |",
        f"| East | {before['trad'].get('east_asian', 0)} | {after['trad'].get('east_asian', 0)} |",
        f"| West | {before['trad'].get('western', 0)} | {after['trad'].get('western', 0)} |",
        f"| other | {before['trad'].get('other', 0)} | {after['trad'].get('other', 0)} |",
        "",
        "### Cells (tradition × projection)",
        "",
        "| cell | old | new |",
        "|---|---:|---:|",
    ]
    keys = sorted(set(before["cells"]) | set(after["cells"]))
    for k in keys:
        t, p = k.split("|", 1)
        lines.append(f"| {t} × {p} | {before['cells'].get(k, 0)} | {after['cells'].get(k, 0)} |")

    lines += [
        "",
        "## Impact on pairs / experiments",
        "",
        f"- Changed works that appear in `pairs.csv`: **{len(in_pairs)}** → `{in_pairs}`",
        f"- Newly excluded works that appear in `pairs.csv`: **{len(newly_excl_in_pairs)}** → `{newly_excl_in_pairs}`",
        "- Result `pairs_*.jsonl` / `singles_*.jsonl` files were **not** modified.",
        "",
        "## Change log",
        "",
        "| sample_id | actions | artist | title | museum type |",
        "|---|---|---|---|---|",
    ]
    for c in changes:
        acts = "; ".join(
            f"{a.get('field')}:{a.get('from', '')}→{a.get('to')} ({a.get('evidence', '')})" for a in c["actions"]
        )
        lines.append(
            f"| `{c['sample_id']}` | {acts} | {(c.get('artist') or '')[:40]} | {(c.get('title') or '')[:40]} | {c.get('museum_type', '')} |"
        )

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("ts", "n_changes", "before", "after", "changed_in_pairs", "newly_excluded_in_pairs")}, indent=2))
    print(f"wrote {REPORT}")
    return summary


if __name__ == "__main__":
    import sys

    dry = "--dry-run" in sys.argv
    apply_corrections(dry_run=dry)
