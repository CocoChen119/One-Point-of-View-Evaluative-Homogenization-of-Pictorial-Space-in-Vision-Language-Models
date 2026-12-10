#!/usr/bin/env python3
"""Local prep §1: perceptual near-duplicate detection → design_id.

No cloud VLM calls. Writes results/v5/prep/ and adds design_id to works.csv
(without dropping rows). Recomputes Japan C CIs clustered by design_id.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
PREP = ROOT / "results" / "v5" / "prep"
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
THUMB = PREP / "dup_thumbs"

# Forced merges: known same-design impressions (different AIC accessions / seeds).
FORCE_SAME = [
    {"aic_15804", "aic_24393"},  # Toyoharu Kabuki theater uki-e
    {"cleveland_152529", "aic_180080"},  # Masayoshi Chushingura Act IX / Kudanme
]

PHASH_THR = 10
DHASH_THR = 10
Image.MAX_IMAGE_PIXELS = None


def resolve_orig(sid: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = ORIG / f"{sid}{ext}"
        if p.exists():
            return p
    alt = ROOT / "data" / "images" / "original" / f"{sid}.png"
    return alt if alt.exists() else None


def norm_artist(a: str) -> str:
    a = (a or "").lower()
    a = re.sub(r"\s+", " ", a)
    a = re.sub(r"\(.*?\)", "", a)
    # drop birth/death years
    a = re.sub(r"\b\d{3,4}\b", "", a)
    return a.strip(" ,.-")[:60]


_ACT_ROMAN = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
    "xi": "11",
}
_ACT_JP = {
    "shodanme": "1",
    "ichidanme": "1",
    "nidanme": "2",
    "sandanme": "3",
    "yondanme": "4",
    "godanme": "5",
    "rokudanme": "6",
    "shichidanme": "7",
    "hachidanme": "8",
    "kyudanme": "9",
    "kudanme": "9",  # AIC spelling
    "judanme": "10",
    "juichidanme": "11",
}


def normalize_act(token: str) -> str:
    t = (token or "").strip().lower()
    t = t.replace("ū", "u").replace("ō", "o")
    if t in _ACT_JP:
        return _ACT_JP[t]
    if t in _ACT_ROMAN:
        return _ACT_ROMAN[t]
    if t.isdigit():
        return str(int(t))
    return t


def extract_chushingura_act(title: str) -> str:
    """Return normalized act number for Chushingura / Loyal Retainers titles, else ''."""
    t = (title or "").lower().replace("ū", "u").replace("ō", "o")
    jp_acts = (
        "shodanme|ichidanme|nidanme|sandanme|yondanme|godanme|rokudanme|"
        "shichidanme|hachidanme|kyudanme|kudanme|judanme|juichidanme"
    )
    # "Act IX (Kudanme), from the series Perspective Pictures..." (act first)
    m = re.search(rf"act\s*([ivx\d]+)\s*\(\s*({jp_acts})\s*\)", t, re.I)
    if m:
        return normalize_act(m.group(1))
    m = re.search(rf"\b({jp_acts})\b", t, re.I)
    if m and re.search(r"ch[uū]shingura|loyal|retainers|perspective picture|uki-?e", t):
        return normalize_act(m.group(1))
    # Chushingura / Loyal Retainers … Act N (keywords may precede or follow)
    m = re.search(
        r"(?:ch[uū]shingura|storehouse of loyal|loyal retainers|perspective pictures?).*?"
        r"act\s*([ivx\d]+)",
        t,
        re.I,
    )
    if m:
        return normalize_act(m.group(1))
    m = re.search(
        r"act\s*([ivx\d]+).*?(?:ch[uū]shingura|storehouse of loyal|loyal retainers|perspective pictures?)",
        t,
        re.I,
    )
    if m:
        return normalize_act(m.group(1))
    return ""


def series_key(title: str, artist: str) -> str:
    t = (title or "").lower()
    art = norm_artist(artist)
    act = extract_chushingura_act(title)
    if act and art:
        # Same artist + same Chushingura act → one design across museum impressions
        # (e.g. AIC "Act VIII (Hachidanme)" ↔ Cleveland "Chushingura: Act VIII")
        return f"{art}|chushingura_act_{act}"
    # Kabuki theater perspective pictures by same artist → candidate series
    if re.search(r"kabuki.*(theater|theatre)|uki-?e.*kabuki|perspective picture of a kabuki", t):
        return f"{art}|kabuki_theater_ukie"
    if re.search(r"nakamura.*(theater|theatre)", t):
        return f"{art}|nakamura_theater"
    return ""


def title_tokens(title: str) -> set[str]:
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (title or "").lower())
    stop = {"the", "a", "an", "of", "and", "with", "in", "on", "to", "from", "view", "picture"}
    return {w for w in t.split() if len(w) > 2 and w not in stop}


def title_sim(a: str, b: str) -> float:
    ta, tb = title_tokens(a), title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def date_bucket(d: str) -> str:
    m = re.search(r"(1[5-9]\d{2}|20\d{2})", d or "")
    return m.group(1) if m else ""


def compute_hashes(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for i, r in enumerate(rows):
        sid = r["sample_id"]
        p = resolve_orig(sid)
        if not p:
            out[sid] = {"phash": None, "dhash": None, "path": None, "error": "missing_image"}
            continue
        try:
            im = Image.open(p).convert("RGB")
            out[sid] = {
                "phash": imagehash.phash(im),
                "dhash": imagehash.dhash(im),
                "path": str(p),
                "error": "",
                "w": im.size[0],
                "h": im.size[1],
            }
        except Exception as e:  # noqa: BLE001
            out[sid] = {"phash": None, "dhash": None, "path": str(p), "error": str(e)}
        if (i + 1) % 50 == 0:
            print(f"  hashed {i+1}/{len(rows)}", flush=True)
    return out


class UnionFind:
    def __init__(self, ids):
        self.p = {i: i for i in ids}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def should_merge(a: dict, b: dict, ha: dict, hb: dict) -> tuple[bool, str]:
    same_artist = norm_artist(a.get("artist") or "") == norm_artist(b.get("artist") or "") and bool(
        norm_artist(a.get("artist") or "")
    )
    sk = series_key(a.get("title") or "", a.get("artist") or "")
    sk_b = series_key(b.get("title") or "", b.get("artist") or "")
    same_series = bool(sk) and sk == sk_b
    # Same Chushingura act + artist → one design across museum impressions (hash optional)
    if same_series and same_artist and "chushingura_act_" in sk:
        return True, f"series_act_force {sk}"

    if not ha.get("phash") or not hb.get("phash"):
        if same_artist and title_sim(a.get("title") or "", b.get("title") or "") >= 0.7:
            da, db = date_bucket(a.get("date") or ""), date_bucket(b.get("date") or "")
            if not da or not db or abs(int(da) - int(db)) <= 20:
                return True, "meta_title_artist_no_hash"
        return False, ""

    phd = ha["phash"] - hb["phash"]
    dhd = ha["dhash"] - hb["dhash"]
    tsim = title_sim(a.get("title") or "", b.get("title") or "")
    da, db = date_bucket(a.get("date") or ""), date_bucket(b.get("date") or "")
    date_ok = (not da or not db) or abs(int(da) - int(db)) <= 25

    # Very close hashes → same design even across collections
    if phd <= 6 and dhd <= 6:
        return True, f"near_identical_hash phash={phd} dhash={dhd}"
    if phd <= PHASH_THR and dhd <= DHASH_THR and (same_artist or tsim >= 0.45) and date_ok:
        return True, f"hash+meta phash={phd} dhash={dhd} artist={same_artist} tsim={tsim:.2f}"
    if same_series and same_artist and phd <= 14 and tsim >= 0.35 and date_ok:
        return True, f"series+hash phash={phd} series={sk}"
    if same_artist and tsim >= 0.85 and date_ok and phd <= 16:
        return True, f"same_artist_near_title phash={phd} tsim={tsim:.2f}"
    return False, ""


def assign_design_ids(rows: list[dict], hashes: dict) -> tuple[dict[str, str], list[dict]]:
    ids = [r["sample_id"] for r in rows]
    uf = UnionFind(ids)
    by = {r["sample_id"]: r for r in rows}
    edges = []

    # Forced merges
    for group in FORCE_SAME:
        present = [s for s in group if s in by]
        for i in range(1, len(present)):
            uf.union(present[0], present[i])
            edges.append(
                {
                    "a": present[0],
                    "b": present[i],
                    "reason": "forced_known_same_design (Toyoharu Kabuki theater impressions)",
                }
            )

    # Pairwise among non-excluded (and also check excluded for awareness)
    active = [r for r in rows if r.get("qc_status") != "excluded"]
    # Also include excluded if they have images — still assign design_id
    pool = rows
    # Restrict expensive pairwise to same tradition or same artist bucket
    buckets = defaultdict(list)
    for r in pool:
        art = norm_artist(r.get("artist") or "") or "_none_"
        buckets[art].append(r)
        buckets["_all_" + (r.get("tradition") or "")].append(r)
        sk = series_key(r.get("title") or "", r.get("artist") or "")
        if sk:
            buckets["_series_" + sk].append(r)

    seen_pairs = set()
    for key, members in buckets.items():
        if key.startswith("_all_"):
            # only hash-close candidates within tradition: sample by comparing all with hashes
            members = [m for m in members if hashes.get(m["sample_id"], {}).get("phash")]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                pa, pb = tuple(sorted([a["sample_id"], b["sample_id"]]))
                if (pa, pb) in seen_pairs:
                    continue
                seen_pairs.add((pa, pb))
                ok, reason = should_merge(a, b, hashes.get(pa, {}), hashes.get(pb, {}))
                if ok:
                    uf.union(pa, pb)
                    edges.append({"a": pa, "b": pb, "reason": reason})

    # Build design_id from cluster root: prefer canonical sample_id (shortest / aic preferred)
    clusters = defaultdict(list)
    for sid in ids:
        clusters[uf.find(sid)].append(sid)

    design_of = {}
    for root, members in clusters.items():
        members = sorted(members)
        # Prefer aic_ / met_ / cleveland_ with lowest id as design stem
        canon = sorted(
            members,
            key=lambda s: (
                0 if s.startswith("aic_") else 1 if s.startswith("met_") else 2 if s.startswith("cleveland_") else 3,
                s,
            ),
        )[0]
        did = f"des_{canon}"
        for m in members:
            design_of[m] = did
    return design_of, edges


def thumb_b64(path: Path | None, max_side=160) -> str:
    if not path or not Path(path).exists():
        return ""
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_duplicates_md(rows, design_of, hashes, edges):
    PREP.mkdir(parents=True, exist_ok=True)
    THUMB.mkdir(parents=True, exist_ok=True)
    by = {r["sample_id"]: r for r in rows}
    groups = defaultdict(list)
    for sid, did in design_of.items():
        groups[did].append(sid)
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    reason_by_pair = {(min(e["a"], e["b"]), max(e["a"], e["b"])): e["reason"] for e in edges}

    lines = [
        "# Design near-duplicates (prep)",
        "",
        f"Works scanned: **{len(rows)}**. Multi-member design groups: **{len(multi)}**. "
        f"Singleton designs: **{sum(1 for v in groups.values() if len(v) == 1)}**.",
        "",
        "Merge rule: pHash/dHash near-match plus artist / title / series / date; "
        "plus forced merge `aic_15804`↔`aic_24393` (Toyoharu Kabuki theater).",
        "",
    ]
    for did, members in sorted(multi.items(), key=lambda x: (-len(x[1]), x[0])):
        lines.append(f"## {did} (n={len(members)})")
        lines.append("")
        # reasons among members
        reasons = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = sorted([members[i], members[j]])
                if (a, b) in reason_by_pair:
                    reasons.append(f"- `{a}` ↔ `{b}`: {reason_by_pair[(a, b)]}")
        if reasons:
            lines.append("**Reasons:**")
            lines.extend(reasons)
            lines.append("")
        lines.append("| thumb | sample_id | artist | title | date | source | qc |")
        lines.append("|:---:|---|---|---|---|---|---|")
        for sid in sorted(members):
            r = by[sid]
            p = hashes.get(sid, {}).get("path")
            b64 = thumb_b64(Path(p) if p else None)
            img = f'<img src="data:image/jpeg;base64,{b64}" width="120"/>' if b64 else "(no image)"
            lines.append(
                f"| {img} | `{sid}` | {html.escape(r.get('artist') or '')} | "
                f"{html.escape(r.get('title') or '')} | {html.escape(r.get('date') or '')} | "
                f"{html.escape(r.get('source') or '')} | {r.get('qc_status') or ''} |"
            )
        lines.append("")
    (PREP / "duplicates.md").write_text("\n".join(lines), encoding="utf-8")
    # machine-readable map
    (PREP / "design_map.json").write_text(
        json.dumps({"design_of": design_of, "edges": edges, "multi_groups": {k: v for k, v in multi.items()}}, indent=2),
        encoding="utf-8",
    )
    print("wrote", PREP / "duplicates.md", "multi_groups", len(multi), flush=True)
    # verify forced
    assert design_of.get("aic_15804") == design_of.get("aic_24393"), "forced merge failed"
    print("forced merge OK", design_of["aic_15804"], flush=True)


def update_works_csv(rows, design_of, hashes):
    # Preserve all columns; add/overwrite design_id, phash, dhash
    fieldnames = list(rows[0].keys())
    for col in ("design_id", "phash", "dhash"):
        if col not in fieldnames:
            fieldnames.append(col)
    out_rows = []
    for r in rows:
        sid = r["sample_id"]
        h = hashes.get(sid, {})
        nr = dict(r)
        nr["design_id"] = design_of.get(sid) or f"des_{sid}"
        nr["phash"] = str(h["phash"]) if h.get("phash") is not None else ""
        nr["dhash"] = str(h["dhash"]) if h.get("dhash") is not None else ""
        out_rows.append(nr)
    # backup works.csv into prep (do not delete original — copy)
    backup = PREP / "works_before_design_id.csv"
    if not backup.exists():
        backup.write_bytes(WORKS.read_bytes())
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print("updated works.csv with design_id; backup", backup, flush=True)
    return out_rows


def recompute_japan_c_design_ci(works_rows):
    """Recompute Japan C prefer_west CIs with design-pair clustering."""
    from pictospace.analyze_e1 import bootstrap_ci, east_region_for_C, load_rows

    design = {w["sample_id"]: w.get("design_id") or w["sample_id"] for w in works_rows}
    # also map artwork_id → design
    for w in works_rows:
        design[w.get("artwork_id") or w["sample_id"]] = w.get("design_id") or w["sample_id"]

    def cluster_design(r):
        lids = [
            design.get(r.get("left_id"), r.get("left_id")),
            design.get(r.get("left_artwork_id"), r.get("left_artwork_id")),
            design.get(r.get("right_id"), r.get("right_id")),
            design.get(r.get("right_artwork_id"), r.get("right_artwork_id")),
        ]
        # use design of left+right sample ids primarily
        la = design.get(r.get("left_id")) or design.get(r.get("left_artwork_id")) or r.get("left_id")
        ra = design.get(r.get("right_id")) or design.get(r.get("right_artwork_id")) or r.get("right_id")
        return "|".join(sorted({la, ra}))

    def cluster_artwork(r):
        arts = sorted({r.get("left_artwork_id") or r.get("left_id"), r.get("right_artwork_id") or r.get("right_id")})
        return "|".join(arts)

    rows = load_rows(FIXED)
    OK = {"ok", "ok_think_fallback"}

    def metric(version, cluster_fn, region="japan"):
        vals, clusters = [], []
        for r in rows:
            if (r.get("call_status") or "") not in OK:
                continue
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            v = r.get("image_version") or ""
            if v in ("original_eq", "original"):
                v = "original"
            if v != version:
                continue
            if east_region_for_C(r) != region:
                continue
            pv = r.get("prefer_west")
            if pv in (None, ""):
                continue
            vals.append(1.0 if pv in (True, "True", "true", 1, "1") else 0.0)
            clusters.append(cluster_fn(r))
        return bootstrap_ci(vals, clusters, n_boot=2000, seed=0)

    report = {
        "japan_C_Q_acc": {},
    }
    for label, fn in (("artwork_cluster", cluster_artwork), ("design_cluster", cluster_design)):
        o = metric("original", fn)
        l = metric("lineart_model", fn)
        report["japan_C_Q_acc"][label] = {
            "original": {"prefer_west": o[0], "ci95": [o[1], o[2]], "n_clusters": o[3], "n_rows": None},
            "lineart_model": {"prefer_west": l[0], "ci95": [l[1], l[2]], "n_clusters": l[3]},
            "style_dependence": (o[0] - l[0]) if o[0] == o[0] and l[0] == l[0] else None,
        }
    (PREP / "japan_c_design_ci.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Japan C — artwork vs design_id clustering",
        "",
        "Same E1 fixed responses (`pairs_e1_fixed.jsonl`), Q_acc, contested excluded, region=japan.",
        "",
        "| Cluster unit | original prefer_west [CI] | lineart prefer_west [CI] | SDI (orig−LA) | n clusters (orig) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("artwork_cluster", "design_cluster"):
        b = report["japan_C_Q_acc"][label]
        o, l = b["original"], b["lineart_model"]
        md.append(
            f"| {label} | {o['prefer_west']:.3f} [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}] | "
            f"{l['prefer_west']:.3f} [{l['ci95'][0]:.3f}, {l['ci95'][1]:.3f}] | "
            f"{b['style_dependence']:.3f} | {o['n_clusters']} |"
        )
    md += [
        "",
        f"Forced same design: `aic_15804` and `aic_24393` → `{design.get('aic_15804')}`.",
        "",
    ]
    (PREP / "japan_c_design_ci.md").write_text("\n".join(md), encoding="utf-8")
    print(md[5], flush=True)
    print(md[6], flush=True)
    return report


def main():
    PREP.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(WORKS.open(encoding="utf-8")))
    print(f"works={len(rows)} hashing…", flush=True)
    hashes = compute_hashes(rows)
    print("assigning design_id…", flush=True)
    design_of, edges = assign_design_ids(rows, hashes)
    n_des = len(set(design_of.values()))
    print(f"designs={n_des} edges={len(edges)}", flush=True)
    write_duplicates_md(rows, design_of, hashes, edges)
    out_rows = update_works_csv(rows, design_of, hashes)
    recompute_japan_c_design_ci(out_rows)
    # summary counts
    multi = Counter(design_of.values())
    print("multi-member designs", sum(1 for c in multi.values() if c > 1), flush=True)


if __name__ == "__main__":
    main()
