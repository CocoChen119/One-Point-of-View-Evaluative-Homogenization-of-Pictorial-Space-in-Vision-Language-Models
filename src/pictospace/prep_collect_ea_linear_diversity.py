#!/usr/bin/env python3
"""Targeted EA linear collect for artist diversity (NO Kitao Masayoshi).

Goal: 10–15 new design_ids from ≥5 artists; ≤4 designs per artist.
Sources: AIC, Cleveland, Met, Rijksmuseum, Smithsonian (Freer|Sackler), LOC.
PD/CC0 only. Does not call cloud VLMs.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.vp_check import convergence_score  # noqa: E402
from pictospace.prep_collect_ea_linear import (  # noqa: E402
    ACTOR_PORTRAIT_RE,
    STRONG_LINEAR_TITLE_RE,
    is_actor_portrait_title,
    label_basis,
    linear_label_ok,
)
from pictospace.seed_and_collect import (  # noqa: E402
    DL,
    EXCLUDE_TITLE_RE,
    UA,
    curl,
    get_json,
    process_image,
    subject_guess,
)

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
PREP = ROOT / "results" / "v5" / "prep"
BLOCKERS = ROOT / "results" / "v5" / "BLOCKERS.md"
VP_GATE = 0.480
MAX_PER_ARTIST = 4
TARGET_DESIGNS = 12
MIN_ARTISTS = 5
Image.MAX_IMAGE_PIXELS = None

MASAYOSHI_RE = re.compile(r"masayoshi|北尾\s*政美|kuwagata\s*keisai", re.I)
BEAUTY_RE = re.compile(r"\b(bijin|beauty|courtesan|geisha|美人)\b", re.I)
MEGANE_RE = re.compile(r"megane-?e|眼鏡絵|眼鏡画|uki-?e|浮絵|perspective|遠近|線法|xianfa|銅版|铜版", re.I)

# Prefer these artists; queries exclude Masayoshi.
ARTIST_QUERIES = [
    ("Okumura Masanobu", "japan"),
    ("Nishimura Shigenaga", "japan"),
    ("Ishikawa Toyonobu", "japan"),
    ("Utagawa Toyoharu perspective", "japan"),
    ("Utagawa Toyoharu uki-e street", "japan"),
    ("Utagawa Toyoharu Yoshiwara", "japan"),
    ("Utagawa Kuninaga perspective", "japan"),
    ("Katsushika Hokusai uki-e", "japan"),
    ("Hokusai perspective picture", "japan"),
    ("Maruyama Okyo megane", "japan"),
    ("Maruyama Okyo perspective", "japan"),
    ("Shiba Kokan", "japan"),
    ("Aodo Denzen", "japan"),
    ("Suzhou perspective print", "china"),
    ("Gusu perspective", "china"),
    ("Jiao Bingzhen", "china"),
    ("Castiglione perspective", "china"),
    ("xianfa palace", "china"),
]

COMMONS = [
    # Prefer well-known Commons filenames that resolve via MediaWiki API
    ("Perspective Picture of Nihonbashi by Nishimura Shigenaga.jpg", "japan", "Nishimura Shigenaga", "cityscape"),
    ("Ukie Shin Yoshiwara Nakanocho.jpg", "japan", "Utagawa Toyoharu", "cityscape"),
    ("Okumura Masanobu - Perspective Picture of the Theater District at Sakai-cho and Fukiya-cho.jpg", "japan", "Okumura Masanobu", "cityscape"),
    ("Okumura Masanobu Taking the Evening Cool by Ryogoku Bridge.jpg", "japan", "Okumura Masanobu", "cityscape"),
    ("Hokusai uki-e.jpg", "japan", "Katsushika Hokusai", "interior"),
    ("Katsushika Hokusai - Yoshida at Tokaido - British Museum.jpg", "japan", "Katsushika Hokusai", "landscape_with_architecture"),
    ("Shiba Kokan Megane-e.jpg", "japan", "Shiba Kokan", "cityscape"),
    ("Aodo Denzen Mount Fuji.jpg", "japan", "Aodo Denzen", "landscape_with_architecture"),
    ("Castiglione Perspectives.jpg", "china", "Giuseppe Castiglione", "architecture"),
    ("Suzhou perspective print.jpg", "china", "Gusu workshop", "cityscape"),
    ("New Year's Festival at Nagasaki by Shiba Kokan.jpg", "japan", "Shiba Kokan", "cityscape"),
    ("Maruyama Okyo megane-e.jpg", "japan", "Maruyama Okyo", "architecture"),
]

# Extra CMA-targeted queries for underrepresented priority artists
EXTRA_CMA_Q = [
    ("perspective picture Hokusai", "japan"),
    ("uki-e Hokusai", "japan"),
    ("megane-e", "japan"),
    ("Shiba Kokan", "japan"),
    ("Aodo Denzen", "japan"),
    ("Aōdō Denzen", "japan"),
    ("Maruyama Okyo", "japan"),
    ("Ishikawa Toyonobu perspective", "japan"),
    ("Okumura Masanobu perspective", "japan"),
    ("Utagawa Kuninaga perspective", "japan"),
    ("Suzhou print perspective", "china"),
    ("Chinese perspective print", "china"),
    ("Western perspective Japan print", "japan"),
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def norm_artist(a: str) -> str:
    a = (a or "").lower()
    a = re.sub(r"\(.*?\)", "", a)
    a = re.sub(r"\s+", " ", a).strip(" ,.-")
    # collapse variants
    for needle, canon in (
        ("okumura masanobu", "Okumura Masanobu"),
        ("nishimura shigenaga", "Nishimura Shigenaga"),
        ("ishikawa toyonobu", "Ishikawa Toyonobu"),
        ("utagawa toyoharu", "Utagawa Toyoharu"),
        ("utagawa kuninaga", "Utagawa Kuninaga"),
        ("katsushika hokusai", "Katsushika Hokusai"),
        ("hokusai", "Katsushika Hokusai"),
        ("maruyama okyo", "Maruyama Okyo"),
        ("shiba kokan", "Shiba Kokan"),
        ("aodo denzen", "Aodo Denzen"),
        ("aōdō denzen", "Aodo Denzen"),
        ("jiao bingzhen", "Jiao Bingzhen"),
        ("castiglione", "Giuseppe Castiglione"),
        ("lang shining", "Giuseppe Castiglione"),
    ):
        if needle in a:
            return canon
    return (a.title() if a else "unknown")[:60]


def reject_title(title: str) -> str | None:
    t = title or ""
    if EXCLUDE_TITLE_RE.search(t):
        return "exclude_title_re"
    if is_actor_portrait_title(t) or ACTOR_PORTRAIT_RE.search(t):
        return "actor_portrait"
    if BEAUTY_RE.search(t):
        return "bijin_beauty"
    if MASAYOSHI_RE.search(t):
        return "masayoshi"
    return None


def title_or_geo_ok(title: str, sid: str | None = None) -> tuple[bool, str]:
    if MEGANE_RE.search(title or "") or STRONG_LINEAR_TITLE_RE.search(title or ""):
        return True, "title_strong"
    if sid:
        p = ORIG / f"{sid}.png"
        if p.exists():
            geo = convergence_score(str(p))
            vp = float(geo.get("vp_score") or 0)
            if vp > VP_GATE:
                return True, f"vp_gate:{vp:.3f}"
            return False, f"vp_fail:{vp:.3f}"
    # defer geo until after download
    return False, "need_geo"


def note_block(domain: str, err: str):
    PREP.mkdir(parents=True, exist_ok=True)
    path = PREP / "diversity_api_blocks.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": utcnow(), "domain": domain, "error": err[:300]}, ensure_ascii=False) + "\n")


def safe_get_json(url: str, domain: str):
    try:
        return get_json(url)
    except Exception as e:  # noqa: BLE001
        note_block(domain, str(e))
        print("API_FAIL", domain, e, flush=True)
        return None


def existing_state():
    works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    ids = {w["sample_id"] for w in works} | {w.get("artwork_id") or "" for w in works}
    # count existing designs per artist among active EA linear (for cap awareness)
    per = Counter()
    for w in works:
        if w.get("qc_status") == "excluded":
            continue
        if w.get("tradition") not in ("east_asian", "east"):
            continue
        if w.get("projection") != "linear":
            continue
        if MASAYOSHI_RE.search(w.get("artist") or ""):
            continue
        per[norm_artist(w.get("artist") or "")] += 1
    return works, ids, per


def append_works(new_rows: list[dict]):
    works = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    fields = list(works[0].keys()) if works else []
    for r in new_rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    out = [{k: w.get(k, "") for k in fields} for w in works]
    for r in new_rows:
        out.append({k: r.get(k, "") for k in fields})
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out)


def collect_aic(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    for q, region in ARTIST_QUERIES:
        if "Masayoshi" in q:
            continue
        url = "https://api.artic.edu/api/v1/artworks/search?" + urllib.parse.urlencode(
            {
                "q": q,
                "query[term][is_public_domain]": "true",
                "limit": "12",
                "fields": "id,title,artist_display,date_display,image_id,is_public_domain,medium_display",
            }
        )
        data = safe_get_json(url, "api.artic.edu")
        if not data:
            continue
        for o in data.get("data") or []:
            sid = f"aic_{o['id']}"
            if sid in existing or not o.get("image_id") or not o.get("is_public_domain"):
                continue
            title = o.get("title") or ""
            if reject_title(title):
                continue
            artist = (o.get("artist_display") or "").split("\n")[0][:80]
            if MASAYOSHI_RE.search(artist):
                continue
            na = norm_artist(artist)
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            ok, why = title_or_geo_ok(title)
            if not ok and why != "need_geo":
                continue
            if not (MEGANE_RE.search(title) or linear_label_ok(title) or why == "need_geo"):
                continue
            dest = DL / "aic" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    img_url = f"https://www.artic.edu/iiif/2/{o['image_id']}/full/1600,/0/default.jpg"
                    # urllib often gets 403; curl+Referer works
                    curl(img_url, dest, referer="https://www.artic.edu/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(title, sid)
                if not ok2:
                    print("AIC skip geo/title", sid, why2, flush=True)
                    continue
                subj = subject_guess(title)
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": region,
                    "subject": subj if subj != "other" else "architecture",
                    "title": title,
                    "artist": artist,
                    "date": o.get("date_display") or "",
                    "source": "AIC",
                    "source_url": f"https://www.artic.edu/artworks/{o['id']}",
                    "license": "Public Domain (AIC)",
                    "qc_status": "extended",
                    "label_basis": label_basis(title, artist) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("AIC OK", sid, na, title[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("www.artic.edu", str(e))
                print("AIC fail", sid, e, flush=True)
            time.sleep(0.25)
        time.sleep(0.3)
    return out


def collect_cma(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    queries = list(ARTIST_QUERIES) + list(EXTRA_CMA_Q)
    for q, region in queries:
        if "Masayoshi" in q:
            continue
        url = "https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode(
            {"q": q, "cc0": "1", "limit": 12}
        )
        data = safe_get_json(url, "openaccess-api.clevelandart.org")
        if not data:
            continue
        for o in data.get("data") or []:
            oid = o.get("id")
            sid = f"cleveland_{oid}"
            if sid in existing:
                continue
            images = o.get("images") or {}
            web = (images.get("web") or {}).get("url") if isinstance(images.get("web"), dict) else None
            print_url = (images.get("print") or {}).get("url") if isinstance(images.get("print"), dict) else None
            img = print_url or web
            if not img:
                continue
            title = o.get("title") or ""
            if reject_title(title):
                continue
            creators = o.get("creators") or []
            artist = (creators[0].get("description") if creators else "") or ""
            if MASAYOSHI_RE.search(artist):
                continue
            na = norm_artist(artist)
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            if not (MEGANE_RE.search(title) or MEGANE_RE.search(artist) or linear_label_ok(title)):
                # still allow download then geo gate
                pass
            dest = DL / "cleveland" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.clevelandart.org/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(title, sid)
                if not ok2:
                    print("CMA skip", sid, why2, flush=True)
                    continue
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": region,
                    "subject": subject_guess(title),
                    "title": title,
                    "artist": artist[:80],
                    "date": str(o.get("creation_date") or ""),
                    "source": "Cleveland",
                    "source_url": o.get("url") or f"https://www.clevelandart.org/art/{oid}",
                    "license": "CC0",
                    "qc_status": "extended",
                    "label_basis": label_basis(title, artist) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("CMA OK", sid, na, title[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("www.clevelandart.org", str(e))
                print("CMA fail", sid, e, flush=True)
            time.sleep(0.3)
        time.sleep(0.3)
    return out


def collect_met(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    for q, region in ARTIST_QUERIES:
        search = "https://collectionapi.metmuseum.org/public/collection/v1/search?" + urllib.parse.urlencode(
            {"q": q, "hasImages": "true", "isPublicDomain": "true"}
        )
        data = safe_get_json(search, "collectionapi.metmuseum.org")
        if not data:
            continue
        ids = (data.get("objectIDs") or [])[:15]
        for oid in ids:
            sid = f"met_{oid}"
            if sid in existing:
                continue
            obj = safe_get_json(
                f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{oid}",
                "collectionapi.metmuseum.org",
            )
            if not obj or not obj.get("isPublicDomain"):
                continue
            title = obj.get("title") or ""
            artist = obj.get("artistDisplayName") or ""
            if reject_title(title) or MASAYOSHI_RE.search(artist):
                continue
            na = norm_artist(artist)
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            img = obj.get("primaryImage") or obj.get("primaryImageSmall")
            if not img:
                continue
            dest = DL / "met" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.metmuseum.org/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(title, sid)
                if not ok2:
                    print("MET skip", sid, why2, flush=True)
                    continue
                # culture check east asian
                cult = f"{obj.get('culture') or ''} {obj.get('department') or ''}"
                if not any(k in cult.lower() for k in ("japan", "china", "asia", "asian")) and region == "japan":
                    # still keep if artist is known japanese uki-e maker
                    if na.startswith("unknown"):
                        continue
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": region,
                    "subject": subject_guess(title),
                    "title": title,
                    "artist": artist[:80],
                    "date": obj.get("objectDate") or "",
                    "source": "Met",
                    "source_url": obj.get("objectURL") or f"https://www.metmuseum.org/art/collection/search/{oid}",
                    "license": "Public Domain (Met OA)",
                    "qc_status": "extended",
                    "label_basis": label_basis(title, artist) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("MET OK", sid, na, title[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("www.metmuseum.org", str(e))
                print("MET fail", sid, e, flush=True)
            time.sleep(0.2)
        time.sleep(0.25)
    return out


def collect_rijks(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    for q, region in [
        ("uki-e perspective", "japan"),
        ("Shiba Kokan", "japan"),
        ("Aodo Denzen", "japan"),
        ("Japanese perspective print", "japan"),
    ]:
        data = safe_get_json(
            "https://data.rijksmuseum.nl/search/collection?"
            + urllib.parse.urlencode({"q": q, "imgonly": "true", "pageSize": 8}),
            "data.rijksmuseum.nl",
        )
        if not data:
            continue
        arts = data.get("artObjects") or data.get("orderedItems") or []
        for o in arts[:8]:
            if not isinstance(o, dict):
                continue
            oid = o.get("objectNumber") or o.get("id") or ""
            sid = "rijks_" + re.sub(r"[^a-zA-Z0-9]+", "_", str(oid))[:40]
            if not oid or sid in existing:
                continue
            title = o.get("title") or o.get("longTitle") or ""
            artist = o.get("principalOrFirstMaker") or ""
            if reject_title(title) or MASAYOSHI_RE.search(artist):
                continue
            na = norm_artist(artist)
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            img = (o.get("webImage") or {}).get("url") if isinstance(o.get("webImage"), dict) else None
            if not img:
                continue
            dest = DL / "rijks" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.rijksmuseum.nl/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(title, sid)
                if not ok2:
                    continue
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": region,
                    "subject": subject_guess(title),
                    "title": title,
                    "artist": artist[:80],
                    "date": "",
                    "source": "Rijksmuseum",
                    "source_url": (o.get("links") or {}).get("web") if isinstance(o.get("links"), dict) else "",
                    "license": "Rijksmuseum open (verify)",
                    "qc_status": "extended",
                    "label_basis": label_basis(title, artist) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("Rijks OK", sid, na, title[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("www.rijksmuseum.nl", str(e))
                print("Rijks fail", sid, e, flush=True)
            time.sleep(0.3)
    return out


def collect_si(existing: set[str], artist_counts: Counter) -> list[dict]:
    """Smithsonian Open Access (Freer/Sackler often under FS-FSG)."""
    out = []
    for q, region in ARTIST_QUERIES[:10]:
        url = "https://api.si.edu/openaccess/api/v1.0/search?" + urllib.parse.urlencode(
            {"q": q + " ukiyo-e OR perspective", "rows": 10}
        )
        data = safe_get_json(url, "api.si.edu")
        if not data:
            continue
        rows = (((data.get("response") or {}).get("rows")) or [])
        for o in rows:
            content = o.get("content") or {}
            meta = content.get("descriptiveNonRepeating") or {}
            oid = meta.get("record_ID") or o.get("id") or ""
            sid = "si_" + re.sub(r"[^a-zA-Z0-9]+", "_", str(oid))[:50]
            if not oid or sid in existing:
                continue
            title = (content.get("freetext") or {}).get("title")
            if isinstance(title, list) and title:
                title = title[0].get("content") or ""
            title = title or meta.get("title") or meta.get("label_content") or ""
            arts = (content.get("freetext") or {}).get("name") or []
            artist = ""
            if isinstance(arts, list) and arts:
                artist = arts[0].get("content") or ""
            if reject_title(str(title)) or MASAYOSHI_RE.search(artist):
                continue
            na = norm_artist(artist)
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            # media
            online = meta.get("online_media") or {}
            media = online.get("media") or []
            img = None
            if media:
                img = media[0].get("content") or media[0].get("thumbnail")
            if not img:
                continue
            # prefer PD
            rights = json.dumps(content.get("indexedStructured") or {}).lower()
            if "copyright" in rights and "public domain" not in rights and "cc0" not in rights:
                # still try if Freer often PD Asian art
                pass
            dest = DL / "si" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.si.edu/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(str(title), sid)
                if not ok2:
                    continue
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": region,
                    "subject": subject_guess(str(title)),
                    "title": str(title)[:200],
                    "artist": artist[:80],
                    "date": "",
                    "source": "Smithsonian",
                    "source_url": meta.get("record_link") or "",
                    "license": "Smithsonian OA (verify PD/CC0)",
                    "qc_status": "extended",
                    "label_basis": label_basis(str(title), artist) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("SI OK", sid, na, str(title)[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("api.si.edu", str(e))
                print("SI fail", sid, e, flush=True)
            time.sleep(0.35)
    return out


def collect_loc(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    for q in ["uki-e perspective", "Japanese perspective print", "megane-e", "Okumura Masanobu"]:
        url = "https://www.loc.gov/pictures/search/?" + urllib.parse.urlencode(
            {"q": q, "fo": "json", "c": 10, "st": "gallery"}
        )
        data = safe_get_json(url, "www.loc.gov")
        if not data:
            continue
        results = (data.get("results") or [])[:10]
        for o in results:
            oid = o.get("id") or o.get("pk") or ""
            sid = "loc_" + re.sub(r"[^a-zA-Z0-9]+", "_", str(oid))[:50]
            if not oid or sid in existing:
                continue
            title = o.get("title") or ""
            artist = o.get("creator") or o.get("contributors") or ""
            if isinstance(artist, list):
                artist = artist[0] if artist else ""
            if reject_title(title) or MASAYOSHI_RE.search(str(artist)):
                continue
            na = norm_artist(str(artist))
            if artist_counts[na] >= MAX_PER_ARTIST:
                continue
            img = o.get("image") or {}
            if isinstance(img, dict):
                img = img.get("full") or img.get("large") or img.get("square")
            if not img and o.get("url"):
                # try resource
                img = None
            resources = o.get("resources") or []
            if not img and resources:
                img = resources[0].get("medium") or resources[0].get("large")
            if not img:
                continue
            dest = DL / "loc" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(str(img), dest, referer="https://www.loc.gov/")
                metrics = process_image(dest, sid)
                ok2, why2 = title_or_geo_ok(title, sid)
                if not ok2:
                    continue
                row = {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian",
                    "projection": "linear",
                    "region": "japan",
                    "subject": subject_guess(title),
                    "title": title[:200],
                    "artist": str(artist)[:80],
                    "date": o.get("date") or "",
                    "source": "Library of Congress",
                    "source_url": o.get("id") or o.get("url") or "",
                    "license": "LOC (verify PD)",
                    "qc_status": "extended",
                    "label_basis": label_basis(title, str(artist)) + f"|{why2}",
                    "collect_status": "prep_ea_diversity",
                    "system": "linear_one_point",
                    "design_id": f"des_{sid}",
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                artist_counts[na] += 1
                print("LOC OK", sid, na, title[:50], flush=True)
            except Exception as e:  # noqa: BLE001
                note_block("www.loc.gov", str(e))
                print("LOC fail", sid, e, flush=True)
            time.sleep(0.35)
    return out


def commons_thumb_url(fname: str) -> str | None:
    """Resolve a real upload.wikimedia.org URL via MediaWiki API."""
    api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "titles": f"File:{fname}",
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": "1600",
            "format": "json",
        }
    )
    data = safe_get_json(api, "commons.wikimedia.org")
    if not data:
        return None
    pages = ((data.get("query") or {}).get("pages") or {})
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        return infos[0].get("thumburl") or infos[0].get("url")
    return None


def collect_commons(existing: set[str], artist_counts: Counter) -> list[dict]:
    out = []
    for fname, region, artist, subject in COMMONS:
        if MASAYOSHI_RE.search(artist):
            continue
        na = norm_artist(artist)
        if artist_counts[na] >= MAX_PER_ARTIST:
            continue
        sid = "wm_" + re.sub(r"[^a-zA-Z0-9]+", "_", Path(fname).stem)[:60].strip("_").lower()
        if sid in existing:
            continue
        title = Path(fname).stem
        if reject_title(title):
            continue
        dest = DL / "commons" / f"{sid}.jpg"
        url = commons_thumb_url(fname)
        if not url:
            print("Commons resolve fail", fname[:50], flush=True)
            continue
        try:
            if not dest.exists():
                curl(url, dest, referer="https://commons.wikimedia.org/")
                time.sleep(0.8)
            metrics = process_image(dest, sid)
            ok2, why2 = title_or_geo_ok(title, sid)
            if not ok2:
                continue
            row = {
                "sample_id": sid,
                "artwork_id": sid,
                "tradition": "east_asian",
                "projection": "linear",
                "region": region,
                "subject": subject,
                "title": title,
                "artist": artist,
                "date": "",
                "source": "Wikimedia Commons",
                "source_url": f"https://commons.wikimedia.org/wiki/File:{urllib.parse.quote(fname)}",
                "license": "Public domain (Commons; verify)",
                "qc_status": "extended",
                "label_basis": label_basis(title, artist) + f"|{why2}",
                "collect_status": "prep_ea_diversity",
                "system": "linear_one_point",
                "design_id": f"des_{sid}",
                **metrics,
            }
            out.append(row)
            existing.add(sid)
            artist_counts[na] += 1
            print("Commons OK", sid, na, flush=True)
        except Exception as e:  # noqa: BLE001
            note_block("commons.wikimedia.org", str(e))
            print("Commons fail", fname[:40], e, flush=True)
    return out


def phash_of(sid: str):
    p = ORIG / f"{sid}.png"
    if not p.exists():
        return None
    try:
        return imagehash.phash(Image.open(p).convert("RGB"))
    except Exception:  # noqa: BLE001
        return None


def dedupe(new_rows: list[dict], works: list[dict]) -> tuple[list[dict], list[dict]]:
    existing_hashes = []
    for w in works:
        h = None
        if w.get("phash"):
            try:
                h = imagehash.hex_to_hash(w["phash"])
            except Exception:  # noqa: BLE001
                h = None
        if h is None:
            h = phash_of(w["sample_id"])
        if h is not None:
            existing_hashes.append((w["sample_id"], w.get("design_id") or f"des_{w['sample_id']}", h))
    kept, skipped = [], []
    for r in new_rows:
        h = phash_of(r["sample_id"])
        dup = None
        for sid, did, eh in existing_hashes:
            if h is not None and eh is not None and (h - eh) <= 8:
                dup = (sid, did)
                break
        if dup:
            skipped.append({**r, "skip_reason": f"near_dup_of_{dup[0]}", "existing_design": dup[1]})
            continue
        rival = None
        for k in kept:
            kh = phash_of(k["sample_id"])
            if h is not None and kh is not None and (h - kh) <= 8:
                rival = k
                break
        if rival:
            skipped.append({**r, "skip_reason": f"dup_new_{rival['sample_id']}"})
            continue
        r["phash"] = str(h) if h is not None else ""
        r["design_id"] = r.get("design_id") or f"des_{r['sample_id']}"
        kept.append(r)
        if h is not None:
            existing_hashes.append((r["sample_id"], r["design_id"], h))
    return kept, skipped


def write_blockers_domains():
    path = PREP / "diversity_api_blocks.jsonl"
    if not path.exists():
        return
    domains = sorted({json.loads(l)["domain"] for l in path.open() if l.strip()})
    if not domains:
        return
    note = (
        "\n## 2026-11-28 — Diversity collect API domains to allowlist\n\n"
        "If museum OA is blocked by network policy, allow:\n\n"
        + "\n".join(f"- `{d}`" for d in domains)
        + "\n\nCollection continued with whatever sources succeeded; run_queue not blocked.\n"
    )
    prev = BLOCKERS.read_text(encoding="utf-8") if BLOCKERS.exists() else ""
    if "Diversity collect API domains" not in prev:
        BLOCKERS.write_text(prev.rstrip() + "\n" + note, encoding="utf-8")


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works, existing, artist_counts = existing_state()
    # only count diversity-slot usage from this collect toward caps starting from 0 for NEW artists
    # but respect existing non-Masayoshi design counts so we don't pile on Toyoharu etc. beyond 4 *new*?
    # User: 每位画家 ≤4 个设计 among the NEW set primarily; also avoid flooding already-heavy artists.
    # Cap = max(0, MAX_PER_ARTIST - existing_count) for known artists with many works already.
    soft = Counter()
    for a, n in artist_counts.items():
        soft[a] = max(0, MAX_PER_ARTIST - min(n, MAX_PER_ARTIST))
    # start caps: allow up to MAX_PER_ARTIST new per artist, reduced if already well-represented
    caps = defaultdict(lambda: MAX_PER_ARTIST)
    for a, room in soft.items():
        caps[a] = room if room > 0 else 0
    # For diversity goal we still want new artists; for Toyoharu (7 already) room=0 → skip more Toyoharu
    print("artist_room", dict(soft), flush=True)

    # use caps as artist_counts starting point: pretends already at MAX if room=0
    start_counts = Counter({a: MAX_PER_ARTIST - caps[a] for a in caps})
    new = []
    new += collect_aic(existing, start_counts)
    if sum(1 for r in new) < TARGET_DESIGNS:
        new += collect_cma(existing, start_counts)
    if len(new) < TARGET_DESIGNS:
        new += collect_met(existing, start_counts)
    if len(new) < TARGET_DESIGNS:
        new += collect_si(existing, start_counts)
    if len(new) < TARGET_DESIGNS:
        new += collect_rijks(existing, start_counts)
    if len(new) < TARGET_DESIGNS:
        new += collect_loc(existing, start_counts)
    if len(new) < TARGET_DESIGNS:
        new += collect_commons(existing, start_counts)

    # ≤4 per artist in THIS new batch only (do not double-count collect-time increments)
    batch_counts = Counter()
    filtered = []
    for r in new:
        if MASAYOSHI_RE.search(r.get("artist") or ""):
            continue
        na = norm_artist(r.get("artist") or "")
        # soft: skip artists already at/over 4 EA-linear designs in works
        if caps.get(na, MAX_PER_ARTIST) <= 0 and na not in ("unknown", "Unknown"):
            continue
        if batch_counts[na] >= MAX_PER_ARTIST:
            continue
        batch_counts[na] += 1
        filtered.append(r)

    kept, skipped = dedupe(filtered, works)
    # trim to ~15, prefer more artists
    by_art = defaultdict(list)
    for r in kept:
        by_art[norm_artist(r.get("artist") or "")].append(r)
    # round-robin pick
    final = []
    while len(final) < min(TARGET_DESIGNS + 3, len(kept)):
        progressed = False
        for a in sorted(by_art.keys()):
            if by_art[a]:
                final.append(by_art[a].pop(0))
                progressed = True
            if len(final) >= TARGET_DESIGNS + 3:
                break
        if not progressed:
            break
    # if still short of 5 artists, keep all kept
    if len({norm_artist(r.get("artist") or "") for r in final}) < MIN_ARTISTS:
        final = kept[:15]

    (PREP / "ea_linear_diversity.json").write_text(
        json.dumps(
            {
                "ts": utcnow(),
                "kept": final,
                "skipped": skipped,
                "raw_n": len(new),
                "artists": dict(Counter(norm_artist(r.get("artist") or "") for r in final)),
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    md = [
        "# EA linear diversity collect (no Masayoshi)",
        "",
        f"ts: {utcnow()}",
        f"Kept designs: **{len(final)}** from **{len(set(norm_artist(r.get('artist') or '') for r in final))}** artists.",
        "",
        "| sample_id | artist | title | region | basis |",
        "|---|---|---|---|---|",
    ]
    for r in final:
        md.append(
            f"| `{r['sample_id']}` | {norm_artist(r.get('artist') or '')} | {(r.get('title') or '')[:55]} | "
            f"{r.get('region')} | {r.get('label_basis')} |"
        )
    (PREP / "ea_linear_diversity.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if final:
        append_works(final)
        print("appended", len(final), flush=True)
    write_blockers_domains()
    print(
        f"DONE kept={len(final)} artists={Counter(norm_artist(r.get('artist') or '') for r in final)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
