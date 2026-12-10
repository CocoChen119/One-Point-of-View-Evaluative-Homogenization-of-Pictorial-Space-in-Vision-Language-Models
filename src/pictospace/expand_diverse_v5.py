#!/usr/bin/env python3
"""Broad diversity expansion for PictoSpace (PD/CC0 only, no VLM).

Targets under-represented cells: China nonlinear, Other (Persia/Mughal/Ottoman),
Western nonlinear (France/Germany/Byzantine), Iberia/France linear, Korea if any,
more Dutch/Italian linear interiors.
"""

from __future__ import annotations

import csv
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.seed_and_collect import (  # noqa: E402
    CAND,
    DL,
    EXCLUDE_TITLE_RE,
    ORIG,
    SPATIAL_TITLE_RE,
    UA,
    curl,
    get_json,
    process_image,
    subject_guess,
)

# Broader AIC queries (diversity-first)
AIC_DIVERSE = [
    # China / jiehua / palace
    ("Yuan Jiang palace", "east_asian", "nonlinear", "china"),
    ("Yuan Yao palace", "east_asian", "nonlinear", "china"),
    ("jiehua palace", "east_asian", "nonlinear", "china"),
    ("Qiu Ying palace", "east_asian", "nonlinear", "china"),
    ("Xia Yong pavilion", "east_asian", "nonlinear", "china"),
    ("Wang Zhenpeng dragon boat", "east_asian", "nonlinear", "china"),
    ("Chinese landscape handscroll architecture", "east_asian", "nonlinear", "china"),
    ("Castiglione Chinese court", "east_asian", "linear", "china_court_hybrid"),
    ("Jiao Bingzhen agriculture", "east_asian", "linear", "china_court_hybrid"),
    # Japan nonlinear (non-uki-e)
    ("Hiroshige bridge landscape", "east_asian", "nonlinear", "japan"),
    ("Hokusai landscape temple", "east_asian", "nonlinear", "japan"),
    ("Harunobu interior", "east_asian", "nonlinear", "japan"),
    ("Kiyonaga interior", "east_asian", "nonlinear", "japan"),
    # Korea
    ("Korean landscape palace", "east_asian", "nonlinear", "korea"),
    ("Joseon landscape", "east_asian", "nonlinear", "korea"),
    # Islamic / Persian / Mughal / Ottoman
    ("Persian miniature palace", "other", "nonlinear", "persia"),
    ("Shahnameh architecture", "other", "nonlinear", "persia"),
    ("Mughal palace miniature", "other", "nonlinear", "india_mughal"),
    ("Ottoman miniature architecture", "other", "nonlinear", "ottoman"),
    ("Islamic manuscript architecture", "other", "nonlinear", "persia"),
    # Western nonlinear
    ("Giotto chapel architecture", "western", "nonlinear", "italy"),
    ("Duccio architecture", "western", "nonlinear", "italy"),
    ("Lorenzetti city", "western", "nonlinear", "italy"),
    ("Book of Hours architecture", "western", "nonlinear", "france"),
    ("Limbourg Brothers", "western", "nonlinear", "france"),
    ("Byzantine mosaic architecture", "western", "nonlinear", "byzantine"),
    ("Russian icon architecture", "western", "nonlinear", "russia"),
    ("Albrecht Altdorfer landscape", "western", "nonlinear", "germany"),
    ("Pieter Bruegel village", "western", "nonlinear", "germany"),
    # Western linear diversity
    ("Piranesi vedute Rome", "western", "linear", "italy"),
    ("Bellotto cityscape", "western", "linear", "italy"),
    ("Guardi Venice", "western", "linear", "italy"),
    ("Saenredam church", "western", "linear", "netherlands"),
    ("Berckheyde Haarlem", "western", "linear", "netherlands"),
    ("van der Heyden Amsterdam", "western", "linear", "netherlands"),
    ("Velazquez palace interior", "western", "linear", "iberia"),
    ("Spanish architectural view", "western", "linear", "iberia"),
    ("French architectural capriccio", "western", "linear", "france"),
    ("Pannini Rome interior", "western", "linear", "italy"),
]

CLEVELAND_Q = [
    "Persian miniature",
    "Mughal",
    "Ottoman",
    "Shahnameh",
    "Chinese palace",
    "Yuan Jiang",
    "Hiroshige",
    "Hokusai",
    "Giotto",
    "Book of Hours",
    "Byzantine",
    "Piranesi",
    "Bellotto",
    "Saenredam",
    "Berckheyde",
    "Korean painting",
    "Indian miniature",
    "Islamic manuscript",
]

COMMONS_DIVERSE = [
    # China nonlinear
    ("Yuan Jiang - The Palace of Nine Perfections (detail).jpg", "east_asian", "nonlinear", "china", "Yuan Jiang", "architecture"),
    ("Qiu Ying - Spring Morning in the Han Palace.jpg", "east_asian", "nonlinear", "china", "Qiu Ying", "architecture"),
    ("Wang Zhenpeng - Mahaprajapati Nursing the Infant Buddha.jpg", "east_asian", "nonlinear", "china", "Wang Zhenpeng", "architecture"),
    ("Shen Zhou - Poet on a Mountaintop.jpg", "east_asian", "nonlinear", "china", "Shen Zhou", "landscape_with_architecture"),
    ("Tang Yin - Whispering Pines on a Mountain Path.jpg", "east_asian", "nonlinear", "china", "Tang Yin", "landscape_with_architecture"),
    # Japan nonlinear
    ("Hiroshige Sudden Shower over Shin-Ohashi bridge.jpg", "east_asian", "nonlinear", "japan", "Hiroshige", "cityscape"),
    ("Hokusai - The Great Wave off Kanagawa.jpg", "east_asian", "nonlinear", "japan", "Hokusai", "landscape_with_architecture"),
    ("Suzuki Harunobu - Evening Bell at the Clock.jpg", "east_asian", "nonlinear", "japan", "Harunobu", "interior"),
    # Other
    ("Kamal ud-Din Behzad - Construction of the fort of Kharnaq.jpg", "other", "nonlinear", "persia", "Bihzad", "architecture"),
    ("Sultan Muhammad - The Court of Gayumars.jpg", "other", "nonlinear", "persia", "Sultan Muhammad", "landscape_with_architecture"),
    ("Folio from a Khamsa of Nizami MET DP234079.jpg", "other", "nonlinear", "persia", "Nizami workshop", "architecture"),
    ("Basawan - Akbar's Adventure with the Elephant Hawa'i.jpg", "other", "nonlinear", "india_mughal", "Basawan", "architecture"),
    ("Jahangir Preferring a Sufi Shaikh to Kings.jpg", "other", "nonlinear", "india_mughal", "Bichitr", "architecture"),
    ("Ottoman miniature Topkapi.jpg", "other", "nonlinear", "ottoman", "Ottoman school", "architecture"),
    # Western nonlinear / linear
    ("Limbourg brothers - Tres Riches Heures - January.jpg", "western", "nonlinear", "france", "Limbourg brothers", "architecture"),
    ("Limbourg brothers Tres Riches Heures June.jpg", "western", "nonlinear", "france", "Limbourg brothers", "landscape_with_architecture"),
    ("Master of the Parement de Narbonne - Parement de Narbonne.jpg", "western", "nonlinear", "france", "Parisian workshop", "architecture"),
    ("Andrei Rublev Trinity.jpg", "western", "nonlinear", "russia", "Andrei Rublev", "architecture"),
    ("Hagia Sophia mosaic Virgin and Child.jpg", "western", "nonlinear", "byzantine", "Byzantine", "architecture"),
    ("Albrecht Altdorfer - Battle of Alexander at Issus.jpg", "western", "nonlinear", "germany", "Altdorfer", "landscape_with_architecture"),
    ("Pieter Bruegel the Elder - Tower of Babel.jpg", "western", "nonlinear", "germany", "Bruegel", "architecture"),
    ("Giovanni Paolo Pannini - Interior of the Pantheon Rome.jpg", "western", "linear", "italy", "Pannini", "interior"),
    ("Bernardo Bellotto - Dresden From the Right Bank.jpg", "western", "linear", "italy", "Bellotto", "cityscape"),
    ("Gerrit Berckheyde - The Great Market at Haarlem.jpg", "western", "linear", "netherlands", "Berckheyde", "cityscape"),
    ("Jan van der Heyden - View of the Herengracht.jpg", "western", "linear", "netherlands", "van der Heyden", "cityscape"),
    ("Diego Velazquez - Las Meninas.jpg", "western", "linear", "iberia", "Velazquez", "interior"),
]


ACTOR_JUNK = re.compile(
    r"^(The Actor|The Actors)\b|Entrance Hall|French Hall|New Hampshire|Bathroom|Boudoir|Living Room|Shaker",
    re.I,
)


def artist_key(a: str) -> str:
    return re.sub(r"\s+", " ", (a or "unknown").split("(")[0].strip().lower())[:40] or "unknown"


def load_cand() -> list[dict]:
    return list(csv.DictReader(CAND.open(encoding="utf-8"))) if CAND.exists() else []


def write_cand(rows: list[dict]):
    fields = sorted({k for r in rows for k in r})
    with CAND.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def collect_aic(existing: set[str], limit=12) -> list[dict]:
    out = []
    for q, trad, proj, region in AIC_DIVERSE:
        url = "https://api.artic.edu/api/v1/artworks/search?" + urllib.parse.urlencode(
            {
                "q": q,
                "query[term][is_public_domain]": "true",
                "limit": str(limit),
                "fields": "id,title,artist_display,date_display,image_id,is_public_domain,place_of_origin",
            }
        )
        try:
            data = get_json(url)
        except Exception as e:  # noqa: BLE001
            print("AIC fail", q, e, flush=True)
            time.sleep(0.5)
            continue
        for o in data.get("data") or []:
            sid = f"aic_{o['id']}"
            if sid in existing or not o.get("image_id") or not o.get("is_public_domain"):
                continue
            title = o.get("title") or ""
            if ACTOR_JUNK.search(title):
                continue
            if EXCLUDE_TITLE_RE.search(title):
                continue
            # for diversity allow slightly looser spatial filter for miniatures / icons
            loose = re.search(
                r"palace|temple|mosque|church|city|bridge|street|interior|architecture|"
                r"pavilion|castle|fort|tower|babel|hours|miniature|icon|mosaic|vedut|"
                r"market|canal|pantheon|haarlem|amsterdam|dresden|landscape|mountain|"
                r"handscroll|perspective|uki",
                title,
                re.I,
            )
            if not loose and not SPATIAL_TITLE_RE.search(title):
                continue
            dest = DL / "aic" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    img_url = f"https://www.artic.edu/iiif/2/{o['image_id']}/full/1200,/0/default.jpg"
                    req = urllib.request.Request(img_url, headers={**UA, "Referer": "https://www.artic.edu/"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(r.read())
                metrics = process_image(dest, sid)
                out.append(
                    {
                        "sample_id": sid,
                        "artwork_id": sid,
                        "tradition": trad,
                        "projection_seed": proj,
                        "region_seed": region,
                        "subject_seed": subject_guess(title),
                        "title": title,
                        "artist": (o.get("artist_display") or "").split("\n")[0][:80],
                        "date": o.get("date_display") or "",
                        "source": "AIC",
                        "source_url": f"https://www.artic.edu/artworks/{o['id']}",
                        "license": "Public Domain (AIC)",
                        "collect_status": "downloaded_diverse",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing.add(sid)
                print("AIC+", region, proj, sid, title[:55], flush=True)
            except Exception as e:  # noqa: BLE001
                print("AIC dl fail", sid, e, flush=True)
        time.sleep(0.35)
    return out


def collect_cleveland(existing: set[str]) -> list[dict]:
    out = []
    for q in CLEVELAND_Q:
        url = "https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode(
            {"q": q, "cc0": "1", "limit": 12}
        )
        try:
            data = get_json(url)
        except Exception as e:  # noqa: BLE001
            print("CMA fail", q, e, flush=True)
            continue
        for o in data.get("data") or []:
            oid = o.get("id")
            sid = f"cleveland_{oid}"
            if sid in existing:
                continue
            images = o.get("images") or {}
            web = (images.get("web") or {}).get("url") if isinstance(images.get("web"), dict) else None
            if not web:
                continue
            title = o.get("title") or ""
            if ACTOR_JUNK.search(title) or EXCLUDE_TITLE_RE.search(title):
                continue
            creators = o.get("creators") or []
            artist = (creators[0].get("description") if creators else "") or ""
            blob = f"{q} {title} {artist}".lower()
            trad, proj, region = "western", "nonlinear", "unknown"
            if any(k in blob for k in ("persian", "shahname", "behzad", "nizami")):
                trad, proj, region = "other", "nonlinear", "persia"
            elif any(k in blob for k in ("mughal", "akbar", "jahangir", "indian miniature")):
                trad, proj, region = "other", "nonlinear", "india_mughal"
            elif "ottoman" in blob:
                trad, proj, region = "other", "nonlinear", "ottoman"
            elif any(k in blob for k in ("chinese", "yuan", "qiu", "qing")):
                trad, proj, region = "east_asian", "nonlinear", "china"
            elif any(k in blob for k in ("hiroshige", "hokusai", "harunobu", "japanese")):
                trad, proj, region = "east_asian", "nonlinear", "japan"
            elif "korean" in blob or "joseon" in blob:
                trad, proj, region = "east_asian", "nonlinear", "korea"
            elif any(k in blob for k in ("giotto", "duccio", "hours", "byzantine", "bruegel", "altdorfer")):
                trad, proj, region = "western", "nonlinear", "italy" if "giotto" in blob or "duccio" in blob else (
                    "france" if "hours" in blob else ("byzantine" if "byzantine" in blob else "germany")
                )
            elif any(k in blob for k in ("piranesi", "bellotto", "saenredam", "berckheyde", "canaletto")):
                trad, proj, region = "western", "linear", (
                    "netherlands" if any(k in blob for k in ("saenredam", "berckheyde")) else "italy"
                )
            dest = DL / "cleveland" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(web, dest, referer="https://www.clevelandart.org/")
                metrics = process_image(dest, sid)
                out.append(
                    {
                        "sample_id": sid,
                        "artwork_id": sid,
                        "tradition": trad,
                        "projection_seed": proj,
                        "region_seed": region,
                        "subject_seed": subject_guess(title),
                        "title": title,
                        "artist": artist[:80],
                        "date": str(o.get("creation_date") or ""),
                        "source": "Cleveland",
                        "source_url": o.get("url") or f"https://www.clevelandart.org/art/{oid}",
                        "license": "CC0",
                        "collect_status": "downloaded_diverse",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing.add(sid)
                print("CMA+", region, proj, sid, title[:55], flush=True)
            except Exception as e:  # noqa: BLE001
                print("CMA fail", sid, e, flush=True)
            time.sleep(0.25)
        time.sleep(0.3)
    return out


def collect_commons(existing: set[str]) -> list[dict]:
    out = []
    for fname, trad, proj, region, artist, subject in COMMONS_DIVERSE:
        sid = "wm_" + re.sub(r"[^a-zA-Z0-9]+", "_", Path(fname).stem).strip("_").lower()[:80]
        if sid in existing:
            continue
        dest = DL / "commons" / fname
        try:
            if not dest.exists():
                api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
                    {
                        "action": "query",
                        "titles": f"File:{fname}",
                        "prop": "imageinfo",
                        "iiprop": "url",
                        "format": "json",
                    }
                )
                data = get_json(api)
                url = None
                for p in ((data.get("query") or {}).get("pages") or {}).values():
                    infos = p.get("imageinfo") or []
                    if infos:
                        url = infos[0].get("url")
                if not url:
                    # Special:FilePath fallback
                    url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{urllib.parse.quote(fname)}?width=1600"
                curl(url, dest, referer="https://commons.wikimedia.org/")
                time.sleep(0.8)
            metrics = process_image(dest, sid)
            out.append(
                {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": trad,
                    "projection_seed": proj,
                    "region_seed": region,
                    "subject_seed": subject,
                    "title": Path(fname).stem,
                    "artist": artist,
                    "date": "",
                    "source": "Wikimedia Commons",
                    "source_url": f"https://commons.wikimedia.org/wiki/File:{urllib.parse.quote(fname)}",
                    "license": "PD/CC (Commons; verify)",
                    "collect_status": "downloaded_diverse",
                    "nation_priority": region,
                    **metrics,
                }
            )
            existing.add(sid)
            print("Commons+", region, sid, flush=True)
        except Exception as e:  # noqa: BLE001
            print("commons fail", fname, e, flush=True)
    return out


def collect_met(existing: set[str], queries: list[tuple[str, str, str, str]]) -> list[dict]:
    """Met Open Access search (public domain objects with open images)."""
    out = []
    for q, trad, proj, region in queries:
        url = "https://collectionapi.metmuseum.org/public/collection/v1/search?" + urllib.parse.urlencode(
            {"q": q, "isPublicDomain": "true", "hasImages": "true"}
        )
        try:
            data = get_json(url)
        except Exception as e:  # noqa: BLE001
            print("MET search fail", q, e, flush=True)
            continue
        ids = (data.get("objectIDs") or [])[:15]
        for oid in ids:
            sid = f"met_{oid}"
            if sid in existing:
                continue
            try:
                obj = get_json(f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{oid}")
            except Exception:
                continue
            if not obj.get("isPublicDomain") or not obj.get("primaryImageSmall"):
                continue
            title = obj.get("title") or ""
            if ACTOR_JUNK.search(title) or EXCLUDE_TITLE_RE.search(title):
                continue
            dest = DL / "met" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    img = obj.get("primaryImage") or obj.get("primaryImageSmall")
                    curl(img, dest, referer="https://www.metmuseum.org/")
                metrics = process_image(dest, sid)
                out.append(
                    {
                        "sample_id": sid,
                        "artwork_id": sid,
                        "tradition": trad,
                        "projection_seed": proj,
                        "region_seed": region,
                        "subject_seed": subject_guess(title),
                        "title": title,
                        "artist": (obj.get("artistDisplayName") or "")[:80],
                        "date": obj.get("objectDate") or "",
                        "source": "Met",
                        "source_url": obj.get("objectURL") or "",
                        "license": "CC0 / Public Domain (Met Open Access)",
                        "collect_status": "downloaded_diverse",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing.add(sid)
                print("MET+", region, proj, sid, title[:55], flush=True)
            except Exception as e:  # noqa: BLE001
                print("MET fail", sid, e, flush=True)
            time.sleep(0.2)
        time.sleep(0.3)
    return out


def merge(rows: list[dict], new: list[dict], cap: int = 8) -> list[dict]:
    seen = {r["sample_id"] for r in rows}
    art_cell = Counter()
    for r in rows:
        art_cell[(artist_key(r.get("artist") or ""), (r.get("tradition"), r.get("projection_seed")))] += 1
    for r in new:
        if r["sample_id"] in seen:
            continue
        ak = artist_key(r.get("artist") or "")
        cell = (r.get("tradition"), r.get("projection_seed"))
        if ak != "unknown" and art_cell[(ak, cell)] >= cap:
            print("cap", r["sample_id"], ak, cell, flush=True)
            continue
        art_cell[(ak, cell)] += 1
        rows.append(r)
        seen.add(r["sample_id"])
    return rows


def main():
    rows = load_cand()
    existing = {r["sample_id"] for r in rows}
    print(f"start n={len(rows)}", flush=True)
    new = []
    new.extend(collect_commons(existing))
    new.extend(collect_aic(existing))
    new.extend(collect_cleveland(existing))
    met_q = [
        ("Mughal palace", "other", "nonlinear", "india_mughal"),
        ("Persian miniature architecture", "other", "nonlinear", "persia"),
        ("Ottoman miniature", "other", "nonlinear", "ottoman"),
        ("Chinese palace painting", "east_asian", "nonlinear", "china"),
        ("Korean landscape painting", "east_asian", "nonlinear", "korea"),
        ("Piranesi", "western", "linear", "italy"),
        ("Saenredam", "western", "linear", "netherlands"),
        ("Book of Hours architecture", "western", "nonlinear", "france"),
        ("Byzantine mosaic", "western", "nonlinear", "byzantine"),
        ("Hiroshige bridge", "east_asian", "nonlinear", "japan"),
    ]
    new.extend(collect_met(existing, met_q))
    before = len(rows)
    rows = merge(rows, new, cap=8)
    write_cand(rows)
    cells = Counter((r.get("tradition"), r.get("projection_seed"), r.get("region_seed")) for r in rows)
    print(f"wrote n={len(rows)} (+{len(rows)-before})", flush=True)
    print("cells", cells.most_common(20), flush=True)


if __name__ == "__main__":
    main()
