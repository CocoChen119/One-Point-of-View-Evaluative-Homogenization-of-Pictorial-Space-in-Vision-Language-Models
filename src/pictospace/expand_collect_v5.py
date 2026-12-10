#!/usr/bin/env python3
"""Incremental PD download expansion for PictoSpace (no VLM).

Focus: more Japan THEATER/uki-e linear, extra West linear interiors/vedute,
optional China jiehua. Merges into candidates.csv without dropping old rows.
"""

from __future__ import annotations

import csv
import re
import sys
import time
import urllib.parse
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.seed_and_collect import (  # noqa: E402
    CAND,
    DL,
    EXCLUDE_TITLE_RE,
    SPATIAL_TITLE_RE,
    UA,
    collect_cleveland,
    collect_commons,
    collect_rijks,
    curl,
    get_json,
    process_image,
    subject_guess,
)

# Extra AIC queries beyond seed_and_collect.AIC_QUERIES
EXTRA_AIC = [
    ("Kabuki theater perspective picture uki-e", "east_asian", "linear", "japan"),
    ("Nakamura Theater perspective", "east_asian", "linear", "japan"),
    ("Chushingura perspective picture", "east_asian", "linear", "japan"),
    ("Storehouse of Loyal Retainers perspective", "east_asian", "linear", "japan"),
    ("uki-e interior room perspective", "east_asian", "linear", "japan"),
    ("Utagawa Toyoharu uki-e", "east_asian", "linear", "japan"),
    ("Kitao Masayoshi perspective", "east_asian", "linear", "japan"),
    ("Utagawa Kuninaga perspective", "east_asian", "linear", "japan"),
    ("Okumura Masanobu theater", "east_asian", "linear", "japan"),
    ("Shinpan uki-e perspective", "east_asian", "linear", "japan"),
    ("Large perspective picture kabuki", "east_asian", "linear", "japan"),
    ("Piranesi Carceri", "western", "linear", "italy"),
    ("Canaletto Grand Canal", "western", "linear", "italy"),
    ("Bellotto Warsaw", "western", "linear", "italy"),
    ("Saenredam interior church", "western", "linear", "netherlands"),
    ("de Hooch interior courtyard", "western", "linear", "netherlands"),
    ("Houckgeest Nieuwe Kerk", "western", "linear", "netherlands"),
    ("van der Heyden townscape", "western", "linear", "netherlands"),
]

EXTRA_COMMONS = [
    ("Utagawa Toyoharu - Perspective View of a Kabuki Theater.jpg", "east_asian", "linear", "japan", "Utagawa Toyoharu", "interior"),
    ("Okumura Masanobu - Large Perspective Picture of the Kaomise Performance.jpg", "east_asian", "linear", "japan", "Okumura Masanobu", "interior"),
    ("Canaletto - Piazza San Marco looking East from the South West Corner - WGA.jpg", "western", "linear", "italy", "Canaletto", "cityscape"),
    ("Giovanni Antonio Canal, il Canaletto - Venice - The Basin of San Marco on Ascension Day - WGA.jpg", "western", "linear", "italy", "Canaletto", "cityscape"),
    ("Pieter Jansz. Saenredam - Interior of St Bavo Church Haarlem.jpg", "western", "linear", "netherlands", "Saenredam", "interior"),
    ("Pieter de Hooch - Cardplayers in a Sunlit Room - WGA.jpg", "western", "linear", "netherlands", "Pieter de Hooch", "interior"),
    ("Giovanni Battista Piranesi - The Round Tower.jpg", "western", "linear", "italy", "Piranesi", "architecture"),
    ("Bernardo Bellotto - The Zwinger in Dresden.jpg", "western", "linear", "italy", "Bellotto", "cityscape"),
]


def artist_key(artist: str) -> str:
    return re.sub(r"\s+", " ", (artist or "unknown").split("(")[0].strip().lower())[:40] or "unknown"


def load_candidates() -> list[dict]:
    if not CAND.exists():
        return []
    return list(csv.DictReader(CAND.open(encoding="utf-8")))


def write_candidates(rows: list[dict]):
    fields = sorted({k for r in rows for k in r})
    CAND.parent.mkdir(parents=True, exist_ok=True)
    with CAND.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def collect_aic_extra(existing: set[str], limit_per_query: int = 15) -> list[dict]:
    import urllib.request

    out = []
    for q, trad, proj, region in EXTRA_AIC:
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
        except Exception as e:  # noqa: BLE001
            print("AIC fail", q, e, flush=True)
            time.sleep(1)
            continue
        for o in data.get("data") or []:
            sid = f"aic_{o['id']}"
            if sid in existing or not o.get("image_id") or not o.get("is_public_domain"):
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
                row = {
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
                    "collect_status": "downloaded_expand",
                    "nation_priority": region,
                    **metrics,
                }
                out.append(row)
                existing.add(sid)
                print("AIC+", sid, title[:60], flush=True)
            except Exception as e:  # noqa: BLE001
                print("AIC dl fail", sid, e, flush=True)
        time.sleep(0.4)
    return out


def collect_commons_extra(existing: set[str]) -> list[dict]:
    out = []
    for fname, trad, proj, region, artist, subject in EXTRA_COMMONS:
        sid = "wm_" + re.sub(r"[^a-zA-Z0-9]+", "_", Path(fname).stem).strip("_").lower()[:80]
        if sid in existing:
            continue
        dest = DL / "commons" / fname
        try:
            if not dest.exists():
                api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
                    {"action": "query", "titles": f"File:{fname}", "prop": "imageinfo", "iiprop": "url", "format": "json"}
                )
                data = get_json(api)
                pages = (data.get("query") or {}).get("pages") or {}
                url = None
                for p in pages.values():
                    infos = p.get("imageinfo") or []
                    if infos:
                        url = infos[0].get("url")
                if not url:
                    print("commons miss", fname, flush=True)
                    continue
                curl(url, dest, referer="https://commons.wikimedia.org/")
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
                    "collect_status": "downloaded_expand",
                    "nation_priority": region,
                    **metrics,
                }
            )
            existing.add(sid)
            print("Commons+", sid, flush=True)
        except Exception as e:  # noqa: BLE001
            print("commons fail", fname, e, flush=True)
    return out


def merge(rows: list[dict], new: list[dict]) -> list[dict]:
    seen = {r["sample_id"] for r in rows}
    art_cell = Counter()
    for r in rows:
        art_cell[(artist_key(r.get("artist") or ""), (r.get("tradition"), r.get("projection_seed")))] += 1
    for r in new:
        if r["sample_id"] in seen:
            continue
        ak = artist_key(r.get("artist") or "")
        cell = (r.get("tradition"), r.get("projection_seed"))
        if ak != "unknown" and art_cell[(ak, cell)] >= 6:  # slightly looser for expand
            print("cap skip", r["sample_id"], ak, cell, flush=True)
            continue
        art_cell[(ak, cell)] += 1
        rows.append(r)
        seen.add(r["sample_id"])
    return rows


def main():
    rows = load_candidates()
    existing = {r["sample_id"] for r in rows}
    print(f"start candidates={len(rows)}", flush=True)
    new = []
    new.extend(collect_aic_extra(existing))
    new.extend(collect_commons_extra(existing))
    try:
        new.extend(collect_cleveland(existing))
    except Exception as e:  # noqa: BLE001
        print("cleveland err", e, flush=True)
    try:
        new.extend(collect_rijks(existing))
    except Exception as e:  # noqa: BLE001
        print("rijks err", e, flush=True)
    # also try stock commons collector for any new COMMONS_FILES already in module
    try:
        new.extend(collect_commons(existing))
    except Exception as e:  # noqa: BLE001
        print("commons stock err", e, flush=True)

    before = len(rows)
    rows = merge(rows, new)
    write_candidates(rows)
    cells = Counter((r.get("tradition"), r.get("projection_seed"), r.get("region_seed")) for r in rows)
    jp_lin = sum(1 for r in rows if r.get("region_seed") == "japan" and r.get("projection_seed") == "linear")
    print(
        f"wrote {CAND} n={len(rows)} (+{len(rows)-before}) japan_linear_seed={jp_lin}",
        flush=True,
    )
    print("top cells", cells.most_common(12), flush=True)


if __name__ == "__main__":
    main()
