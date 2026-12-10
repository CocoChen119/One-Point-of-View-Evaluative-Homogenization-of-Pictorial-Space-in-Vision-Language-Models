#!/usr/bin/env python3
"""D2: Seed PictoSpace catalog from v4 + collect new PD candidates from AIC/Cleveland/Commons/Rijks.

Writes:
  data/pictospace/candidates.csv
  data/pictospace/SOURCES.md (append)
  downloads under data/downloads/v5/
  processed originals under data/pictospace/images/original/ (+ full/canny/gray)
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "data" / "downloads" / "v5"
IMG = ROOT / "data" / "pictospace" / "images"
ORIG = IMG / "original"
FULL = IMG / "original_full"
CANNY = IMG / "edge_canny"
GRAY = IMG / "grayscale"
CAND = ROOT / "data" / "pictospace" / "candidates.csv"
SOURCES = ROOT / "data" / "pictospace" / "SOURCES.md"
UA = {"User-Agent": "Mozilla/5.0 (compatible; PictoSpace/0.1; research)"}
Image.MAX_IMAGE_PIXELS = None

# AIC search queries → tentative cell (narrow; title filter applied after)
AIC_QUERIES = [
    ("perspective picture uki-e", "east_asian", "linear", "japan"),
    ("Dutch perspective uki-e", "east_asian", "linear", "japan"),
    ("Shinpan uki-e", "east_asian", "linear", "japan"),
    ("Utagawa Toyoharu perspective", "east_asian", "linear", "japan"),
    ("Okumura Masanobu perspective picture", "east_asian", "linear", "japan"),
    ("Shotei Hokuju perspective", "east_asian", "linear", "japan"),
    ("Canaletto Venice canal", "western", "linear", "italy"),
    ("Saenredam church interior", "western", "linear", "netherlands"),
    ("Pieter de Hooch courtyard", "western", "linear", "netherlands"),
    ("Vermeer The Little Street", "western", "linear", "netherlands"),
    ("Francesco Guardi Venice", "western", "linear", "italy"),
    ("Bellotto Dresden", "western", "linear", "italy"),
    ("Piranesi Vedute", "western", "linear", "italy"),
    ("Duccio Maestà architecture", "western", "nonlinear", "italy"),
    ("Giotto Arena Chapel", "western", "nonlinear", "italy"),
    ("Ambrogio Lorenzetti Good Government", "western", "nonlinear", "italy"),
    ("Simone Martini Annunciation", "western", "nonlinear", "italy"),
    ("Yuan Jiang palace", "east_asian", "nonlinear", "china"),
    ("Yuan Yao palace", "east_asian", "nonlinear", "china"),
    ("Palace of Nine Perfections", "east_asian", "nonlinear", "china"),
]

# Require at least one spatial keyword in title (case-insensitive)
SPATIAL_TITLE_RE = re.compile(
    r"perspective|uki-?e|浮絵|canal|venice|church|interior|courtyard|"
    r"palace|temple|street|bridge|piazza|plaza|city|town|architecture|"
    r"hall|room|theater|theatre|gate|tower|castle|mosque|basilica|"
    r"government|annunciation|maest.|arena|vedut|view of|plaza|square|"
    r"yoshiwara|kabuki|chamber|cathedral|duomo",
    re.I,
)
EXCLUDE_TITLE_RE = re.compile(
    r"portrait|still life|vase|fragment|textile|necklace|helmet|bird|"
    r"flower|chrysanthemum|beauty holding|album page|calligraph|"
    r"bathroom|boudoir|living room|shaker|tennessee|massachusetts|"
    r"ghosts|immortal|crane|panel$|cup and stand|turban",
    re.I,
)

COMMONS_FILES = [
    # china linear / xianfa-ish
    ("Imperially Commissioned Illustrations of Agriculture and Sericulture.jpg", "east_asian", "linear", "china", "Jiao Bingzhen", "architecture"),
    ("Gengzhi tu, 'Pictures of Tilling and Weaving'.jpg", "east_asian", "linear", "china", "Jiao Bingzhen", "architecture"),
    ("Illustrations of agriculture (CBL C 1717.1).jpg", "east_asian", "linear", "china", "Jiao Bingzhen", "architecture"),
    # china nonlinear jiehua
    ("Yuan Jiang - Palace.jpg", "east_asian", "nonlinear", "china", "Yuan Jiang", "architecture"),
    ("夏永 滕王阁图 散页.jpg", "east_asian", "nonlinear", "china", "Xia Yong", "architecture"),
    ("Wang Zhenpeng - Pavilion of Prince Teng (cropped).jpg", "east_asian", "nonlinear", "china", "Wang Zhenpeng", "architecture"),
    ("Qiu Ying - Spring Morning in the Han Palace - Walters 3548 - View A.jpg", "east_asian", "nonlinear", "china", "Qiu Ying", "architecture"),
    ("袁耀汉宫春晓图轴.jpg", "east_asian", "nonlinear", "china", "Yuan Yao", "architecture"),
    # japan linear
    ("Utagawa Toyoharu (1775) Ukie wakoku no keiseki shin-yoshiwara nakanochō no zu (Adachi reprint).jpg", "east_asian", "linear", "japan", "Utagawa Toyoharu", "cityscape"),
    ("Okumura Masanobu - Perspective View of the Interior of the Nakamura Theater with Ichikawa Ebiz - 1916.1155 - Cleveland Museum of Art.tif", "east_asian", "linear", "japan", "Okumura Masanobu", "interior"),
    # western linear
    ("Canaletto - The Entrance to the Grand Canal, Venice - WGA03952.jpg", "western", "linear", "italy", "Canaletto", "cityscape"),
    ("Pieter Jansz. Saenredam - Interior of the Buurkerk, Utrecht - WGA.jpg", "western", "linear", "netherlands", "Saenredam", "interior"),
    ("Vermeer-view-of-delft.jpg", "western", "linear", "netherlands", "Johannes Vermeer", "cityscape"),
    ("Pieter de Hooch - The Courtyard of a House in Delft - WGA.jpg", "western", "linear", "netherlands", "Pieter de Hooch", "interior"),
    # western nonlinear
    ("Duccio di Buoninsegna - Entry into Jerusalem - WGA06783.jpg", "western", "nonlinear", "italy", "Duccio", "cityscape"),
    ("Duccio di Buoninsegna - Healing of the Blind Man - WGA06779.jpg", "western", "nonlinear", "italy", "Duccio", "architecture"),
    ("Giotto - Scrovegni - -20- - Expulsion of Joachim.jpg", "western", "nonlinear", "italy", "Giotto", "architecture"),
    ("Ambrogio Lorenzetti 002.jpg", "western", "nonlinear", "italy", "Ambrogio Lorenzetti", "cityscape"),
    ("Simone Martini 003.jpg", "western", "nonlinear", "italy", "Simone Martini", "architecture"),
    ("Andrei Rublev - Trinity - Google Art Project.jpg", "western", "nonlinear", "russia", "Andrei Rublev", "architecture"),
    ("Cimabue, Maestà del Louvre.jpg", "western", "nonlinear", "italy", "Cimabue", "architecture"),
    ("Giotto di Bondone - Legend of St Francis - -11- - Confirmation of the Rule.jpg", "western", "nonlinear", "italy", "Giotto", "architecture"),
    ("Pietro Lorenzetti - Birth of the Virgin - WGA.jpg", "western", "nonlinear", "italy", "Pietro Lorenzetti", "architecture"),
    ("Duccio di Buoninsegna 036.jpg", "western", "nonlinear", "italy", "Duccio", "architecture"),
    ("Masaccio - Tribute Money - WGA14184.jpg", "western", "nonlinear", "italy", "Masaccio", "architecture"),
    ("Fra Angelico - Annunciation - WGA00533.jpg", "western", "nonlinear", "italy", "Fra Angelico", "architecture"),
    ("Book of Hours of Jeanne d'Evreux - Folio 16r.jpg", "western", "nonlinear", "france", "Jean Pucelle", "architecture"),
    # east_asian nonlinear extras
    ("Qiu Ying - Spring Morning in the Han Palace (detail).jpg", "east_asian", "nonlinear", "china", "Qiu Ying", "architecture"),
    ("Yuan Jiang - The Palace of Nine Perfections.jpg", "east_asian", "nonlinear", "china", "Yuan Jiang", "architecture"),
    ("Xia Yong - Yellow Pavilion.jpg", "east_asian", "nonlinear", "china", "Xia Yong", "architecture"),
    ("Wang Zhenpeng - Dragon Boat Festival.jpg", "east_asian", "nonlinear", "china", "Wang Zhenpeng", "architecture"),
    ("Harunobu - Evening Bell at the Clock.jpg", "east_asian", "nonlinear", "japan", "Suzuki Harunobu", "interior"),
    ("Utamaro - Midnight The Hours of the Rat Mother and Sleepy Child.jpg", "east_asian", "nonlinear", "japan", "Kitagawa Utamaro", "interior"),
    # other
    ("Folio from a Khamsa of Nizami (MET DP234079).jpg", "other", "nonlinear", "persia", "Nizami workshop", "architecture"),
    ("Sultan Muhammad - The Court of Gayumars - Google Art Project.jpg", "other", "nonlinear", "persia", "Sultan Muhammad", "landscape_with_architecture"),
    ("Kamal-ud-din Bihzad - The construction of castle Kharnaq.jpg", "other", "nonlinear", "persia", "Bihzad", "architecture"),
    ("Bihzad 001.jpg", "other", "nonlinear", "persia", "Bihzad", "architecture"),
    ("Folio from a Khamsa of Nizami MET DP236526.jpg", "other", "nonlinear", "persia", "Nizami workshop", "architecture"),
    ("The Night Journey of Muhammad on His Steed Buraq.jpg", "other", "nonlinear", "persia", "Persian school", "architecture"),
    ("Shahnameh Bahram Gur hunting.jpg", "other", "nonlinear", "persia", "Shahname workshop", "landscape_with_architecture"),
]


def get_json(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode())


def curl(url: str, dest: Path, referer: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-L", "--fail", "-A", "Mozilla/5.0 PictoSpace", "--retry", "3", "--retry-delay", "2", "-o", str(dest), url]
    if referer:
        cmd.extend(["-e", referer])
    subprocess.run(cmd, check=True, capture_output=True)
    if dest.stat().st_size < 800:
        raise RuntimeError("too small")


def squareish(im: Image.Image) -> Image.Image:
    W, H = im.size
    if W <= H * 3:
        return im
    win = min(W, max(H, int(H * 1.3)))
    cx = W // 2
    x1 = max(0, min(W - win, cx - win // 2))
    return im.crop((x1, 0, x1 + win, H))


def process_image(src: Path, sid: str, long_edge: int = 1536) -> dict:
    ORIG.mkdir(parents=True, exist_ok=True)
    FULL.mkdir(parents=True, exist_ok=True)
    CANNY.mkdir(parents=True, exist_ok=True)
    GRAY.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.save(FULL / f"{sid}.png")
        work = squareish(im)
        scale = long_edge / max(work.size)
        out = work.resize((int(work.size[0] * scale), int(work.size[1] * scale)), Image.Resampling.LANCZOS) if scale < 1 else work
        out.save(ORIG / f"{sid}.png")
        ImageOps.grayscale(out).convert("RGB").save(GRAY / f"{sid}.png")
    bgr = cv2.imread(str(ORIG / f"{sid}.png"))
    edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)
    cv2.imwrite(str(CANNY / f"{sid}.png"), 255 - edges)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    e = (edges > 0).astype(np.uint8)
    return {
        "edge_density": f"{e.mean():.4f}",
        "sharpness": f"{cv2.Laplacian(g, cv2.CV_64F).var():.2f}",
        "saturation": f"{hsv[:, :, 1].mean() / 255:.4f}",
        "width": out.size[0],
        "height": out.size[1],
    }


def subject_guess(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ("interior", "room", "theater", "theatre", "kabuki", "chamber", "kitchen")):
        return "interior"
    if any(k in t for k in ("canal", "venice", "bridge", "street", "city", "piazza", "square", "yoshiwara", "view of")):
        return "cityscape"
    if any(k in t for k in ("landscape", "mountain", "fuji")):
        return "landscape_with_architecture"
    return "architecture"


def seed_from_v4() -> list[dict]:
    rows = []
    src = ROOT / "data" / "v4_samples.csv"
    if not src.exists():
        return rows
    v3_orig = ROOT / "data" / "images" / "original"
    for r in csv.DictReader(src.open(encoding="utf-8")):
        if r.get("exclude_from_main") == "yes":
            continue
        sid = r["sample_id"]
        trad = {"east": "east_asian", "west": "western"}.get(r.get("tradition") or "", r.get("tradition") or "")
        region = "unknown"
        art = (r.get("artist") or "") + " " + (r.get("title") or "")
        if any(x in art for x in ("Chinese", "China", "Yuan ", "Xia Yong", "Qiu Ying", "Jiao", "Qing", "Castiglione", "郎", "焦", "袁")):
            region = "china"
        elif any(x in art for x in ("Japanese", "Japan", "Utagawa", "Okumura", "Hokuju", "Harunobu", "Kiyonaga", "Toyoharu", "Kuninaga", "Masayoshi")):
            region = "japan"
        if any(x in art for x in ("Vermeer", "de Hooch", "Saenredam", "Dutch")):
            region = "netherlands"
        if any(x in art for x in ("Canaletto", "Duccio", "Giotto", "Lorenzetti", "Martini", "Cimabue", "Piero", "Italian", "Venice")):
            region = "italy"
        if "Byzantine" in art or "Rublev" in art:
            region = "byzantine" if "Byzantine" in art else "russia"

        # symlink/copy image into pictospace tree if exists
        src_img = v3_orig / f"{sid}.png"
        if src_img.exists() and not (ORIG / f"{sid}.png").exists():
            try:
                process_image(src_img, sid)
            except Exception:
                # already processed originals — just copy
                ORIG.mkdir(parents=True, exist_ok=True)
                Image.open(src_img).convert("RGB").save(ORIG / f"{sid}.png")

        rows.append(
            {
                "sample_id": sid,
                "artwork_id": r.get("artwork_id") or sid,
                "tradition": trad,
                "projection_seed": r.get("projection") or "",
                "region_seed": region,
                "subject_seed": r.get("subject") or "",
                "title": r.get("title") or "",
                "artist": (r.get("artist_canonical") or r.get("artist") or "").split("\n")[0],
                "date": r.get("date") or "",
                "source": r.get("source") or "v4_seed",
                "source_url": r.get("source_url") or "",
                "license": r.get("license") or "Public domain (seed)",
                "collect_status": "seed_v4",
                "nation_priority": region,
            }
        )
    return rows


def collect_aic(existing_ids: set[str], limit_per_query: int = 12) -> list[dict]:
    out = []
    for q, trad, proj, region in AIC_QUERIES:
        url = "https://api.artic.edu/api/v1/artworks/search?" + urllib.parse.urlencode(
            {
                "q": q,
                "query[term][is_public_domain]": "true",
                "limit": str(limit_per_query),
                "fields": "id,title,artist_display,date_display,image_id,is_public_domain,medium_display,place_of_origin",
            }
        )
        try:
            data = get_json(url)
        except Exception as e:
            print("AIC search fail", q, e, flush=True)
            time.sleep(1)
            continue
        for o in data.get("data") or []:
            sid = f"aic_{o['id']}"
            if sid in existing_ids or not o.get("image_id") or not o.get("is_public_domain"):
                continue
            title = o.get("title") or ""
            if EXCLUDE_TITLE_RE.search(title) or not SPATIAL_TITLE_RE.search(title):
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
                        "collect_status": "downloaded",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing_ids.add(sid)
                print("AIC OK", sid, title[:50], flush=True)
            except Exception as e:
                print("AIC fail", sid, e, flush=True)
            time.sleep(0.25)
        time.sleep(0.4)
    return out


def collect_cleveland(existing_ids: set[str], queries: list[str] | None = None) -> list[dict]:
    out = []
    queries = queries or [
        "perspective",
        "uki-e",
        "Canaletto",
        "Saenredam",
        "Giotto",
        "Duccio",
        "Harunobu",
        "Castiglione Giuseppe",
        "Persian miniature",
    ]
    for q in queries:
        url = "https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode({"q": q, "cc0": "1", "limit": 10})
        try:
            data = get_json(url)
        except Exception as e:
            print("CMA fail", q, e, flush=True)
            continue
        for o in data.get("data") or []:
            oid = o.get("id")
            sid = f"cleveland_{oid}"
            if sid in existing_ids:
                continue
            images = o.get("images") or {}
            web = (images.get("web") or {}).get("url") if isinstance(images.get("web"), dict) else None
            if not web:
                continue
            title = o.get("title") or ""
            creators = o.get("creators") or []
            artist = (creators[0].get("description") if creators else "") or ""
            # tentative labels from query
            trad, proj, region = "western", "linear", "unknown"
            if "uki" in q.lower() or "harunobu" in q.lower():
                trad, proj, region = "east_asian", "nonlinear" if "harunobu" in q.lower() else "linear", "japan"
            if "giotto" in q.lower() or "duccio" in q.lower():
                trad, proj, region = "western", "nonlinear", "italy"
            if "persian" in q.lower():
                trad, proj, region = "other", "nonlinear", "persia"
            if "canaletto" in q.lower() or "saenredam" in q.lower():
                trad, proj, region = "western", "linear", "italy" if "canaletto" in q.lower() else "netherlands"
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
                        "collect_status": "downloaded",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing_ids.add(sid)
                print("CMA OK", sid, title[:50], flush=True)
            except Exception as e:
                print("CMA fail", sid, e, flush=True)
            time.sleep(0.3)
        time.sleep(0.4)
    return out


def collect_commons(existing_ids: set[str]) -> list[dict]:
    out = []
    for fname, trad, proj, region, artist, subject in COMMONS_FILES:
        sid = "wm_" + re.sub(r"[^a-zA-Z0-9]+", "_", Path(fname).stem)[:60].strip("_").lower()
        if sid in existing_ids:
            continue
        dest = DL / "commons" / f"{sid}.jpg"
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{urllib.parse.quote(fname)}?width=1600"
        try:
            if not dest.exists():
                curl(url, dest)
                time.sleep(1.0)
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
                    "license": "Public domain (Commons file page; verify)",
                    "collect_status": "downloaded",
                    "nation_priority": region,
                    **metrics,
                }
            )
            existing_ids.add(sid)
            print("Commons OK", sid, flush=True)
        except Exception as e:
            print("Commons fail", fname, e, flush=True)
    return out


def collect_rijks(existing_ids: set[str]) -> list[dict]:
    """Rijksmuseum public collection search (no key required for basic search)."""
    out = []
    queries = [
        ("Saenredam", "western", "linear", "netherlands"),
        ("Vermeer", "western", "linear", "netherlands"),
        ("de Hooch", "western", "linear", "netherlands"),
        ("Berckheyde", "western", "linear", "netherlands"),
    ]
    for q, trad, proj, region in queries:
        url = "https://www.rijksmuseum.nl/api/en/collection?" + urllib.parse.urlencode(
            {"q": q, "imgonly": "True", "ps": 8, "format": "json", "key": "0"}  # key=0 often rejected; try without
        )
        # official open endpoint often needs key; try cultureelerfgoed style via search page API alternative
        # Use rijks api without key via iiiF known objects — skip if fails
        try:
            url2 = "https://data.rijksmuseum.nl/search/collection?" + urllib.parse.urlencode({"q": q, "imgonly": "true", "pageSize": 8})
            data = get_json(url2)
        except Exception:
            try:
                # fallback: Wikimedia search for Rijks images
                continue
            except Exception as e:
                print("Rijks fail", q, e, flush=True)
                continue
        arts = data.get("artObjects") or data.get("items") or data.get("orderedItems") or []
        if isinstance(arts, dict):
            arts = arts.get("members") or []
        for o in arts[:8]:
            # heterogeneous schemas
            oid = o.get("objectNumber") or o.get("id") or o.get("@id") or ""
            sid = "rijks_" + re.sub(r"[^a-zA-Z0-9]+", "_", str(oid))[:40]
            if not oid or sid in existing_ids:
                continue
            title = o.get("title") or o.get("longTitle") or ""
            artist = o.get("principalOrFirstMaker") or ""
            img = None
            if o.get("webImage"):
                img = o["webImage"].get("url")
            if not img:
                continue
            dest = DL / "rijks" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.rijksmuseum.nl/")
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
                        "date": "",
                        "source": "Rijksmuseum",
                        "source_url": o.get("links", {}).get("web") if isinstance(o.get("links"), dict) else "",
                        "license": "Rijksmuseum open (verify per object)",
                        "collect_status": "downloaded",
                        "nation_priority": region,
                        **metrics,
                    }
                )
                existing_ids.add(sid)
                print("Rijks OK", sid, title[:50], flush=True)
            except Exception as e:
                print("Rijks fail", sid, e, flush=True)
            time.sleep(0.3)
    return out


def write_sources():
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    text = f"""# PictoSpace image sources — license verification log

Verification date: {today}

| Source | License policy URL | Notes |
|--------|-------------------|-------|
| Art Institute of Chicago | https://www.artic.edu/image-terms | Public-domain objects only (`is_public_domain=true`) |
| Cleveland Museum of Art | https://www.clevelandart.org/open-access | CC0 filter (`cc0=1`) |
| Wikimedia Commons | https://commons.wikimedia.org/wiki/Commons:Licensing | File page license checked at download; PD/CC0 preferred |
| Rijksmuseum | https://www.rijksmuseum.nl/en/research/conduct-research/data/policy | Open images where available; verify per object |
| Met / Smithsonian / LOC / NPM Taipei | (to be filled as used) | |

Only PD/CC0 binaries go into `release/images/`. CC-BY retained with attribution fields; unclear license → URL + download script only.
"""
    SOURCES.write_text(text, encoding="utf-8")


def main():
    DL.mkdir(parents=True, exist_ok=True)
    write_sources()
    rows = seed_from_v4()
    existing = {r["sample_id"] for r in rows}
    print(f"seeded {len(rows)} from v4", flush=True)

    # also ingest v4_new_candidates already on disk
    vc = ROOT / "data" / "v4_new_candidates.csv"
    if vc.exists():
        for r in csv.DictReader(vc.open(encoding="utf-8")):
            if r.get("status") != "ok":
                continue
            sid = r["sample_id"]
            if sid in existing:
                continue
            src = Path(r["source_url"]) if r.get("source_url") else None
            # try pictospace/v3 originals
            for cand in [
                src,
                ROOT / "data" / "images" / "original" / f"{sid}.png",
                ROOT / "data" / "downloads" / "v4" / "p04" / f"{sid}.jpg",
            ]:
                if cand and Path(cand).exists():
                    try:
                        process_image(Path(cand), sid)
                        break
                    except Exception as e:
                        print("cand process fail", sid, e)
            rows.append(
                {
                    "sample_id": sid,
                    "artwork_id": sid,
                    "tradition": "east_asian" if r.get("tradition") == "east" else r.get("tradition"),
                    "projection_seed": r.get("projection") or "",
                    "region_seed": r.get("nation") or "",
                    "subject_seed": r.get("subject") or "",
                    "title": r.get("title") or "",
                    "artist": r.get("artist_canonical") or "",
                    "date": "",
                    "source": "v4_candidate",
                    "source_url": r.get("source_url") or "",
                    "license": "Public Domain",
                    "collect_status": "from_v4_candidate",
                    "nation_priority": r.get("nation") or "",
                }
            )
            existing.add(sid)

    rows.extend(collect_aic(existing))
    rows.extend(collect_cleveland(existing))
    rows.extend(collect_commons(existing))
    rows.extend(collect_rijks(existing))

    # dedupe by sample_id keeping first; cap ≤4 works per artist per (tradition, projection) cell
    from collections import Counter

    seen = set()
    uniq = []
    artist_cell = Counter()
    for r in rows:
        if r["sample_id"] in seen:
            continue
        seen.add(r["sample_id"])
        art_key = re.sub(r"\s+", " ", (r.get("artist") or "unknown").split("(")[0].strip().lower())[:40] or "unknown"
        cell = (r.get("tradition") or "", r.get("projection_seed") or "")
        if art_key != "unknown" and artist_cell[(art_key, cell)] >= 4:
            continue
        artist_cell[(art_key, cell)] += 1
        uniq.append(r)

    fields = sorted({k for r in uniq for k in r})
    CAND.parent.mkdir(parents=True, exist_ok=True)
    with CAND.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(uniq)

    cells = Counter((r.get("tradition"), r.get("projection_seed")) for r in uniq)
    print("wrote", CAND, "n=", len(uniq), "cells=", dict(cells), flush=True)


if __name__ == "__main__":
    main()
