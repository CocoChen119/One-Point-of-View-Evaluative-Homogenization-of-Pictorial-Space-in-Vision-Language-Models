#!/usr/bin/env python3
"""Prep §2: targeted East Asian linear PD/CC0 collection only (no other cells).

Goal: ≥20 new uncontested linear designs (one work per design_id, highest resolution).
No cloud VLM. Writes results/v5/prep/ and appends to works.csv as extended.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pictospace.seed_and_collect import (  # noqa: E402
    DL,
    EXCLUDE_TITLE_RE,
    SPATIAL_TITLE_RE,
    UA,
    curl,
    get_json,
    process_image,
    subject_guess,
)

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
PREP = ROOT / "results" / "v5" / "prep"
Image.MAX_IMAGE_PIXELS = None

AIC_Q = [
    ("Okumura Masanobu perspective picture uki-e", "japan"),
    ("Okumura Masanobu Nakamura Theater", "japan"),
    ("Nishimura Shigenaga perspective", "japan"),
    ("Utagawa Toyoharu perspective picture", "japan"),
    ("Utagawa Toyoharu uki-e kabuki", "japan"),
    ("Kitao Masayoshi perspective picture", "japan"),
    ("Utagawa Kuninaga perspective", "japan"),
    ("Katsushika Hokusai perspective picture uki-e", "japan"),
    ("Hokusai uki-e theater", "japan"),
    ("Shiba Kokan copperplate perspective", "japan"),
    ("Aodo Denzen copperplate", "japan"),
    ("uki-e perspective picture architecture", "japan"),
    ("shinpan uki-e perspective street", "japan"),
    ("Qing court perspective painting", "china"),
    ("Castiglione perspective palace", "china"),
    ("Jiao Bingzhen tilling weaving", "china"),
    ("xianfa painting architecture", "china"),
]

CMA_Q = [
    "Okumura Masanobu",
    "Utagawa Toyoharu",
    "Kitao Masayoshi",
    "Utagawa Kuninaga",
    "perspective picture uki-e",
    "uki-e kabuki",
    "Shiba Kokan",
    "Aodo Denzen",
    "perspective picture Japan",
]

COMMONS = [
    ("Okumura Masanobu - Large Perspective Picture of the Kaomise Performance.jpg", "japan", "Okumura Masanobu", "interior"),
    ("Okumura Masanobu - Perspective Picture of the Interior of the Nakamura Theater with Ichikawa Ebiz - 1916.1155 - Cleveland Museum of Art.tif", "japan", "Okumura Masanobu", "interior"),
    ("Utagawa Toyoharu - Perspective View of a Kabuki Theater.jpg", "japan", "Utagawa Toyoharu", "interior"),
    ("Utagawa Toyoharu (1775) Ukie wakoku no keiseki shin-yoshiwara nakanochō no zu (Adachi reprint).jpg", "japan", "Utagawa Toyoharu", "cityscape"),
    ("Nishimura Shigenaga - Perspective Picture of Nihonbashi.jpg", "japan", "Nishimura Shigenaga", "cityscape"),
    ("Kitao Masayoshi - Perspective View of Nihonbashi.jpg", "japan", "Kitao Masayoshi", "cityscape"),
    ("Utagawa Kuninaga - Perspective Picture of a Kabuki Theater.jpg", "japan", "Utagawa Kuninaga", "interior"),
    ("Katsushika Hokusai - Perspective View of a Theater.jpg", "japan", "Katsushika Hokusai", "interior"),
    ("Shiba Kokan - Copperplate Perspective View.jpg", "japan", "Shiba Kokan", "cityscape"),
    ("Aodo Denzen - Perspective View of Mount Fuji.jpg", "japan", "Aodo Denzen", "landscape_with_architecture"),
    ("Imperially Commissioned Illustrations of Agriculture and Sericulture.jpg", "china", "Jiao Bingzhen", "architecture"),
    ("Giuseppe Castiglione - Perspectives of a Palace.jpg", "china", "Giuseppe Castiglione", "architecture"),
]

LINEAR_TITLE = re.compile(
    r"perspective|uki-?e|浮絵|浮絵|xianfa|線法|铜版|銅版|copper.?plate|vedut|"
    r"theater|theatre|kabuki|nakamura|yoshiwara|street|bridge|interior|palace|"
    r"tilling|weaving|gengzhi|耕織",
    re.I,
)

# Actor / role portraits: never treat as linear-spatial candidates.
ACTOR_PORTRAIT_RE = re.compile(
    r"\b(as|actor|portrait|actors?)\b|in the role of|in the role\b",
    re.I,
)
STRONG_LINEAR_TITLE_RE = re.compile(
    r"uki-?e|浮絵|perspective picture|遠近法|線法|xianfa",
    re.I,
)


def is_actor_portrait_title(title: str) -> bool:
    return bool(ACTOR_PORTRAIT_RE.search(title or ""))


def linear_label_ok(title: str, *, strong_geo: bool = False) -> bool:
    """Theater/query_seed alone is insufficient; need uki-e/perspective title or strong geo."""
    t = title or ""
    if is_actor_portrait_title(t):
        return False
    if STRONG_LINEAR_TITLE_RE.search(t):
        return True
    if strong_geo:
        return True
    return False


def label_basis(title: str, artist: str) -> str:
    bits = []
    t = title or ""
    if is_actor_portrait_title(t):
        bits.append("title_actor_portrait_reject")
    if re.search(r"uki-?e|浮絵", t, re.I):
        bits.append("title_has_uki-e")
    if re.search(r"perspective picture|遠近|線法|xianfa", t, re.I):
        bits.append("title_has_perspective")
    if re.search(r"kabuki|theater|theatre|nakamura", t, re.I):
        bits.append("title_has_theater")
    if re.search(r"copper|銅版|铜版", t, re.I):
        bits.append("title_has_copperplate")
    if any(a in (artist or "") for a in ("Toyoharu", "Masanobu", "Kuninaga", "Masayoshi", "Hokusai", "Kokan", "Denzen", "Shigenaga", "Castiglione", "Jiao")):
        bits.append(f"artist_{ (artist or '').split()[0] if artist else 'unk'}")
    # Never allow query_seed alone as a linear basis.
    if not bits:
        return "insufficient_linear_evidence"
    if bits == ["title_has_theater"] or set(bits) <= {"title_has_theater"}:
        return "title_has_theater_alone_insufficient"
    return "|".join(bits)


def load_works() -> list[dict]:
    return list(csv.DictReader(WORKS.open(encoding="utf-8")))


def existing_ids(works: list[dict]) -> set[str]:
    return {w["sample_id"] for w in works} | {w.get("artwork_id") or "" for w in works}


def collect_aic(existing: set[str], limit=12) -> list[dict]:
    out = []
    for q, region in AIC_Q:
        url = "https://api.artic.edu/api/v1/artworks/search?" + urllib.parse.urlencode(
            {
                "q": q,
                "query[term][is_public_domain]": "true",
                "limit": str(limit),
                "fields": "id,title,artist_display,date_display,image_id,is_public_domain,medium_display",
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
            if EXCLUDE_TITLE_RE.search(title) or is_actor_portrait_title(title):
                continue
            if not (SPATIAL_TITLE_RE.search(title) or LINEAR_TITLE.search(title)):
                continue
            if not linear_label_ok(title):
                continue
            # subject: architecture / interior / cityscape preferred
            subj = subject_guess(title)
            if subj not in ("architecture", "interior", "cityscape", "landscape_with_architecture"):
                continue
            dest = DL / "aic" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    img_url = f"https://www.artic.edu/iiif/2/{o['image_id']}/full/1600,/0/default.jpg"
                    req = urllib.request.Request(img_url, headers={**UA, "Referer": "https://www.artic.edu/"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(r.read())
                metrics = process_image(dest, sid)
                artist = (o.get("artist_display") or "").split("\n")[0][:80]
                out.append(
                    {
                        "sample_id": sid,
                        "artwork_id": sid,
                        "tradition": "east_asian",
                        "projection": "linear",
                        "region": region,
                        "subject": subj,
                        "title": title,
                        "artist": artist,
                        "date": o.get("date_display") or "",
                        "source": "AIC",
                        "source_url": f"https://www.artic.edu/artworks/{o['id']}",
                        "license": "Public Domain (AIC)",
                        "qc_status": "extended",
                        "label_basis": label_basis(title, artist),
                        "collect_status": "prep_ea_linear",
                        "system": "linear_one_point",
                        **metrics,
                    }
                )
                existing.add(sid)
                print("AIC OK", sid, title[:55], flush=True)
            except Exception as e:  # noqa: BLE001
                print("AIC fail", sid, e, flush=True)
            time.sleep(0.25)
        time.sleep(0.35)
    return out


def collect_cma(existing: set[str]) -> list[dict]:
    out = []
    for q in CMA_Q:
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
            print_url = (images.get("print") or {}).get("url") if isinstance(images.get("print"), dict) else None
            img = print_url or web
            if not img:
                continue
            title = o.get("title") or ""
            if EXCLUDE_TITLE_RE.search(title) or is_actor_portrait_title(title):
                continue
            if not LINEAR_TITLE.search(title):
                continue
            if not linear_label_ok(title):
                continue
            creators = o.get("creators") or []
            artist = (creators[0].get("description") if creators else "") or ""
            # Japan-ish creators / titles
            blob = (title + " " + artist).lower()
            if not any(k in blob for k in ("japan", "uki", "utagawa", "okumura", "hokusai", "kitao", "shiba", "aodo", "masanobu", "toyoharu", "kuninaga", "masayoshi", "浮")):
                # allow china court perspective
                if not any(k in blob for k in ("china", "qing", "castiglione", "jiao", "xianfa")):
                    continue
            region = "japan"
            if any(k in blob for k in ("china", "qing", "castiglione", "jiao", "xianfa")):
                region = "china"
            dest = DL / "cleveland" / f"{sid}.jpg"
            try:
                if not dest.exists():
                    curl(img, dest, referer="https://www.clevelandart.org/")
                metrics = process_image(dest, sid)
                subj = subject_guess(title)
                out.append(
                    {
                        "sample_id": sid,
                        "artwork_id": sid,
                        "tradition": "east_asian",
                        "projection": "linear",
                        "region": region,
                        "subject": subj,
                        "title": title,
                        "artist": artist[:80],
                        "date": str(o.get("creation_date") or ""),
                        "source": "Cleveland",
                        "source_url": o.get("url") or f"https://www.clevelandart.org/art/{oid}",
                        "license": "CC0",
                        "qc_status": "extended",
                        "label_basis": label_basis(title, artist),
                        "collect_status": "prep_ea_linear",
                        "system": "linear_one_point",
                        **metrics,
                    }
                )
                existing.add(sid)
                print("CMA OK", sid, title[:55], flush=True)
            except Exception as e:  # noqa: BLE001
                print("CMA fail", sid, e, flush=True)
            time.sleep(0.3)
        time.sleep(0.35)
    return out


def collect_commons(existing: set[str]) -> list[dict]:
    out = []
    for fname, region, artist, subject in COMMONS:
        sid = "wm_" + re.sub(r"[^a-zA-Z0-9]+", "_", Path(fname).stem)[:60].strip("_").lower()
        if sid in existing:
            continue
        dest = DL / "commons" / f"{sid}.jpg"
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{urllib.parse.quote(fname)}?width=1600"
        try:
            if not dest.exists():
                curl(url, dest)
                time.sleep(1.0)
            metrics = process_image(dest, sid)
            title = Path(fname).stem
            if is_actor_portrait_title(title) or not linear_label_ok(title):
                print("Commons skip weak/actor", sid, title[:50], flush=True)
                continue
            out.append(
                {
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
                    "label_basis": label_basis(title, artist),
                    "collect_status": "prep_ea_linear",
                    "system": "linear_one_point",
                    **metrics,
                }
            )
            existing.add(sid)
            print("Commons OK", sid, flush=True)
        except Exception as e:  # noqa: BLE001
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


def dedupe_keep_best(new_rows: list[dict], works: list[dict]) -> list[dict]:
    """One work per design: merge with existing by phash; keep highest resolution."""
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
            existing_hashes.append((w["sample_id"], w.get("design_id") or f"des_{w['sample_id']}", h, int(w.get("width") or 0) * int(w.get("height") or 0)))

    kept = []
    skipped = []
    for r in new_rows:
        h = phash_of(r["sample_id"])
        px = int(r.get("width") or 0) * int(r.get("height") or 0)
        # vs existing
        dup_of = None
        for sid, did, eh, epx in existing_hashes:
            if h is not None and eh is not None and (h - eh) <= 8:
                dup_of = (sid, did, epx)
                break
        if dup_of:
            skipped.append({**r, "skip_reason": f"near_dup_of_{dup_of[0]}", "existing_design": dup_of[1]})
            continue
        # vs other new
        rival = None
        for k in kept:
            kh = phash_of(k["sample_id"])
            if h is not None and kh is not None and (h - kh) <= 8:
                rival = k
                break
        if rival:
            rpx = int(rival.get("width") or 0) * int(rival.get("height") or 0)
            if px > rpx:
                skipped.append({**rival, "skip_reason": f"lower_res_than_{r['sample_id']}"})
                kept = [x for x in kept if x["sample_id"] != rival["sample_id"]]
                kept.append(r)
            else:
                skipped.append({**r, "skip_reason": f"lower_res_than_{rival['sample_id']}"})
            continue
        r["design_id"] = f"des_{r['sample_id']}"
        r["phash"] = str(h) if h is not None else ""
        kept.append(r)
        if h is not None:
            existing_hashes.append((r["sample_id"], r["design_id"], h, px))
    return kept, skipped


def append_works(works: list[dict], new_rows: list[dict]):
    fields = list(works[0].keys()) if works else []
    for r in new_rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    # fill missing keys
    all_rows = []
    for r in works:
        all_rows.append({k: r.get(k, "") for k in fields})
    for r in new_rows:
        row = {k: r.get(k, "") for k in fields}
        # map projection_seed-style into projection if needed
        if not row.get("projection"):
            row["projection"] = r.get("projection") or "linear"
        all_rows.append(row)
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    works = load_works()
    existing = existing_ids(works)
    print(f"existing works={len(works)} ids={len(existing)}", flush=True)
    new = []
    new += collect_aic(existing)
    new += collect_cma(existing)
    new += collect_commons(existing)
    print(f"raw new downloads={len(new)}", flush=True)
    kept, skipped = dedupe_keep_best(new, works)
    print(f"kept designs={len(kept)} skipped={len(skipped)}", flush=True)
    (PREP / "ea_linear_new.json").write_text(json.dumps({"kept": kept, "skipped": skipped}, indent=2, default=str), encoding="utf-8")
    md = [
        "# East Asian linear collection (prep)",
        "",
        f"Raw downloads: **{len(new)}**. Kept unique designs: **{len(kept)}**. Skipped (dup/lower-res): **{len(skipped)}**.",
        "",
        "Only east_asian · linear; architecture / interior / cityscape preferred. PD/CC0 sources only.",
        "",
        "| sample_id | artist | title | region | subject | label_basis | px |",
        "|---|---|---|---|---|---|---:|",
    ]
    for r in kept:
        px = int(r.get("width") or 0) * int(r.get("height") or 0)
        md.append(
            f"| `{r['sample_id']}` | {r.get('artist','')} | {r.get('title','')[:60]} | {r.get('region')} | "
            f"{r.get('subject')} | {r.get('label_basis')} | {px} |"
        )
    (PREP / "ea_linear_new.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if kept:
        append_works(works, kept)
        print("appended to works.csv", flush=True)
    else:
        print("no new designs kept", flush=True)


if __name__ == "__main__":
    main()
