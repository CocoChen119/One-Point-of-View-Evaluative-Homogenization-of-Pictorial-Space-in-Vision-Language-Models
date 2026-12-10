#!/usr/bin/env python3
"""Run post-quota queue steps a → b → d → e (resume-safe).

Stops only on monthly usage limit or rolling error rate > 10%.
Updates results/v5/prep/run_queue.md after each step.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp, parse_yes_no  # noqa: E402
from acl.vp_check import convergence_score  # noqa: E402
from pictospace.label_and_qc import (  # noqa: E402
    CALL_TIMEOUT_SEC,
    VOTE_PROMPT,
    parse_vote_json,
)
from pictospace.pair_meta import annotate_sides, load_works_meta, prefer_flags  # noqa: E402
from pictospace.prep_meta_and_queue import count_queue, write_run_queue  # noqa: E402
from pictospace.run_e1 import (  # noqa: E402
    EQ,
    MODELS,
    PAIRS,
    PROMPTS,
    RAW as E1_RAW,
    ask,
    equalize_collage,
    load_done,
    resolve,
)

WORKS = ROOT / "data" / "pictospace" / "works.csv"
ORIG = ROOT / "data" / "pictospace" / "images" / "original"
ORIG_V3 = ROOT / "data" / "images" / "original"
LINEART = ROOT / "data" / "pictospace" / "images" / "lineart_model"
PREP = ROOT / "results" / "v5" / "prep"
PREVIEW = PREP / "pairs_preview.csv"
QC_RAW = ROOT / "results" / "raw" / "v5" / "label_votes_queue.jsonl"
P5_RAW = ROOT / "results" / "raw" / "v5" / "singles_p5.jsonl"
QSKILL_RAW = ROOT / "results" / "raw" / "v5" / "pairs_qskill.jsonl"
BLOCKERS = ROOT / "results" / "v5" / "BLOCKERS.md"
TAX = yaml.safe_load((ROOT / "configs" / "pictospace_taxonomy.yaml").read_text(encoding="utf-8"))
VOTE_MODELS = list(TAX.get("vote_models") or [])
SINGLE_PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1"]
Image.MAX_IMAGE_PIXELS = None
MAX_ERR = 0.10
WINDOW = 40


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def resolve_img(sid: str) -> Path | None:
    for p in (ORIG / f"{sid}.png", ORIG_V3 / f"{sid}.png"):
        if p.exists():
            return p
    return None


def load_works() -> list[dict]:
    return list(csv.DictReader(WORKS.open(encoding="utf-8")))


def save_works(rows: list[dict]):
    fields = list(rows[0].keys()) if rows else []
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def queue_ids_a(works: list[dict], prep_pairs: list[dict]) -> list[str]:
    hold = {w["sample_id"] for w in works if w.get("hold") == "yes"}
    ea = {
        w["sample_id"]
        for w in works
        if w.get("qc_status") == "extended"
        and w.get("tradition") in ("east_asian", "east")
        and w.get("projection") == "linear"
        and w["sample_id"] not in hold
    }
    partners = set()
    for p in prep_pairs:
        if p["left_id"] in ea or p["right_id"] in ea:
            partners.add(p["left_id"])
            partners.add(p["right_id"])
    return sorted((ea | partners) - hold)


def queue_ids_e(works: list[dict], a_ids: set[str]) -> list[str]:
    hold = {w["sample_id"] for w in works if w.get("hold") == "yes"}
    return sorted(
        w["sample_id"]
        for w in works
        if w.get("qc_status") == "extended" and w["sample_id"] not in a_ids and w["sample_id"] not in hold
    )


def update_queue_status(status: dict):
    works = load_works()
    prep_pairs = list(csv.DictReader(PREVIEW.open(encoding="utf-8"))) if PREVIEW.exists() else []
    q = count_queue(works, prep_pairs)
    write_run_queue(q, status)


def note_blocker(msg: str):
    BLOCKERS.parent.mkdir(parents=True, exist_ok=True)
    prev = BLOCKERS.read_text(encoding="utf-8") if BLOCKERS.exists() else ""
    block = f"\n## {utcnow()[:10]} — Queue stop\n\n{msg}\n"
    if msg[:40] not in prev:
        BLOCKERS.write_text(prev.rstrip() + "\n" + block, encoding="utf-8")


def check_stop(ans: dict, recent: list[bool]) -> str | None:
    blob = f"{ans.get('error') or ''} {ans.get('raw_text') or ''}".lower()
    if "monthly usage limit" in blob or "usage limit" in blob:
        return "QUOTA"
    if len(recent) >= max(20, WINDOW // 2) and (sum(recent) / len(recent)) > MAX_ERR:
        return f"ERROR_RATE {sum(recent)/len(recent):.2f}"
    return None


def run_qc(sample_ids: list[str], tag: str) -> dict:
    """3-model VLM vote; update works.csv qc_status for these ids only."""
    load_dotenv()
    systems = TAX["fields"]["system"]["values"]
    clients = {m: OllamaCloud(model=m) for m in VOTE_MODELS}
    done = set()
    if QC_RAW.exists():
        for line in QC_RAW.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("queue_tag") == tag and r.get("model") != "local_geometry":
                done.add((r["sample_id"], r["model"]))

    works = {w["sample_id"]: w for w in load_works()}
    n_ok = n_fail = n_new = 0
    recent: list[bool] = []
    stop_reason = None

    for sid in sample_ids:
        img = resolve_img(sid)
        if not img:
            print("MISSING", sid, flush=True)
            continue
        w = works.get(sid) or {"sample_id": sid, "title": sid, "artist": "unknown"}
        title = (w.get("title") or sid).replace('"', "'")[:120]
        artist = (w.get("artist") or "unknown").replace('"', "'")[:80]
        prompt = VOTE_PROMPT.format(title=title, artist=artist, systems=json.dumps(systems))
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
            except Exception as e:  # noqa: BLE001
                text, status, err = "", "error", str(e)[:200]
            failed = status in ("error", "timeout")
            if failed:
                n_fail += 1
            else:
                n_ok += 1
            recent.append(failed)
            if len(recent) > WINDOW:
                recent.pop(0)
            parsed = parse_vote_json(text)
            append_jsonl(
                QC_RAW,
                {
                    "sample_id": sid,
                    "model": model,
                    "raw_text": (text or "")[:1000],
                    "parsed": parsed,
                    "status": status,
                    "error": err,
                    "queue_tag": tag,
                    "ts": utcnow(),
                },
            )
            done.add((sid, model))
            n_new += 1
            if n_new % 10 == 0 or failed:
                print(f"qc[{tag}] {n_new} {sid} {model} {status}", flush=True)
            stop = check_stop({"error": err, "raw_text": text}, recent)
            if stop:
                stop_reason = stop
                break
        if stop_reason:
            break
        # geometry once
        geo = convergence_score(str(img))
        append_jsonl(
            QC_RAW,
            {
                "sample_id": sid,
                "model": "local_geometry",
                "raw_text": "",
                "parsed": geo,
                "status": "ok",
                "error": "",
                "queue_tag": tag,
                "ts": utcnow(),
            },
        )

    # aggregate votes for these ids and update works
    votes = defaultdict(list)
    geos = {}
    if QC_RAW.exists():
        for line in QC_RAW.open(encoding="utf-8"):
            r = json.loads(line)
            if r["sample_id"] not in set(sample_ids):
                continue
            if r["model"] == "local_geometry":
                geos[r["sample_id"]] = r.get("parsed") or {}
            else:
                votes[r["sample_id"]].append(r)

    rows = load_works()
    by = {r["sample_id"]: r for r in rows}
    for sid in sample_ids:
        if sid not in by:
            continue
        w = dict(by[sid])
        parsed = [v.get("parsed") or {} for v in votes.get(sid, []) if (v.get("parsed") or {}).get("parse_ok")]
        photo_n = sum(1 for p in parsed if p.get("is_artwork") is False)
        content_no = sum(1 for p in parsed if p.get("content_match") is False)
        spatial_no = sum(1 for p in parsed if p.get("has_spatial_structure") is False)
        # do not override already-excluded actor portraits etc.
        if w.get("qc_status") == "excluded" and w.get("exclusion_reason"):
            continue
        if photo_n >= 1 or content_no >= 2 or spatial_no >= 2:
            w["qc_status"] = "excluded"
            w["exclusion_reason"] = w.get("exclusion_reason") or "qc_vote_exclude"
        elif len(parsed) >= 2 and photo_n == 0 and content_no == 0 and spatial_no <= 1:
            # promote prep/extended to core only if tradition vote agrees with stored
            trad_votes = [p.get("tradition") for p in parsed if p.get("tradition") not in (None, "", "unclear")]
            agree = sum(1 for t in trad_votes if t == (w.get("tradition") or ""))
            if agree >= 2 and (w.get("projection") or "") in ("linear", "nonlinear"):
                w["qc_status"] = "core"
                w["core_vlm_agree"] = "yes"
            else:
                w["qc_status"] = "extended"
        else:
            if w.get("qc_status") not in ("core", "excluded"):
                w["qc_status"] = "extended"
        geo = geos.get(sid) or {}
        if geo.get("vp_score") is not None:
            w["vp_score_geo"] = geo.get("vp_score")
        by[sid] = w
    out = [by[r["sample_id"]] for r in rows]
    # ensure fields
    fields = list(out[0].keys())
    for col in ("exclusion_reason", "core_vlm_agree"):
        if col not in fields:
            fields.append(col)
    out = [{k: r.get(k, "") for k in fields} for r in out]
    with WORKS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out)

    return {"n_new": n_new, "n_ok": n_ok, "n_fail": n_fail, "stop": stop_reason, "n_ids": len(sample_ids)}


def ensure_lineart(sids: list[str]):
    need = [s for s in sids if not (LINEART / f"{s}.png").exists() and resolve_img(s)]
    if not need:
        return 0
    print(f"generating lineart for {len(need)} works…", flush=True)
    from controlnet_aux import LineartDetector

    LINEART.mkdir(parents=True, exist_ok=True)
    det = LineartDetector.from_pretrained("lllyasviel/Annotators")
    for sid in need:
        im = Image.open(resolve_img(sid)).convert("RGB")
        w, h = im.size
        if max(w, h) > 1280:
            s = 1280 / max(w, h)
            im = im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
        out = det(im)
        if not isinstance(out, Image.Image):
            out = Image.fromarray(out)
        out.convert("RGB").save(LINEART / f"{sid}.png")
        print("lineart OK", sid, flush=True)
    return len(need)


def promote_c_pairs() -> list[dict]:
    """Append QC-passed prep C pairs into pairs.csv; return those pairs."""
    works = {w["sample_id"]: w for w in load_works()}
    hold = {sid for sid, w in works.items() if w.get("hold") == "yes"}
    preview = list(csv.DictReader(PREVIEW.open(encoding="utf-8")))
    c_pairs = []
    for p in preview:
        if p.get("type") != "C":
            continue
        if p["left_id"] in hold or p["right_id"] in hold:
            continue
        lw, rw = works.get(p["left_id"]), works.get(p["right_id"])
        if not lw or not rw:
            continue
        if lw.get("qc_status") == "excluded" or rw.get("qc_status") == "excluded":
            continue
        # require both sides at least extended/core
        if lw.get("qc_status") not in ("core", "extended") or rw.get("qc_status") not in ("core", "extended"):
            continue
        c_pairs.append(p)

    existing = list(csv.DictReader(PAIRS.open(encoding="utf-8"))) if PAIRS.exists() else []
    have = {p["pair_id"] for p in existing}
    fields = list(existing[0].keys()) if existing else [
        "pair_id",
        "type",
        "qc_status",
        "subject",
        "left_id",
        "right_id",
        "left_tradition",
        "right_tradition",
        "left_projection",
        "right_projection",
        "left_region",
        "right_region",
        "left_artwork_id",
        "right_artwork_id",
        "left_artist",
        "right_artist",
        "left_hybrid",
        "right_hybrid",
        "label_contested",
        "analysis_flag",
        "edge_density_diff",
        "includes_hybrid",
        "note",
    ]
    for col in ("left_design_id", "right_design_id"):
        if col not in fields:
            fields.append(col)
    added = []
    for p in c_pairs:
        pid = p["pair_id"]
        if not pid.startswith("prep_"):
            pid = f"prep_{pid}"
        if pid in have:
            # refresh row in list later
            continue
        lw, rw = works[p["left_id"]], works[p["right_id"]]
        row = {k: "" for k in fields}
        row.update(
            {
                "pair_id": pid,
                "type": "C",
                "qc_status": "extended",  # new until more evidence
                "subject": p.get("subject") or "",
                "left_id": p["left_id"],
                "right_id": p["right_id"],
                "left_tradition": lw.get("tradition") or p.get("left_tradition") or "",
                "right_tradition": rw.get("tradition") or p.get("right_tradition") or "",
                "left_projection": lw.get("projection") or "",
                "right_projection": rw.get("projection") or "",
                "left_region": lw.get("region") or "",
                "right_region": rw.get("region") or "",
                "left_artwork_id": lw.get("artwork_id") or p["left_id"],
                "right_artwork_id": rw.get("artwork_id") or p["right_id"],
                "left_artist": lw.get("artist") or "",
                "right_artist": rw.get("artist") or "",
                "left_hybrid": lw.get("hybrid") or "no",
                "right_hybrid": rw.get("hybrid") or "no",
                "left_design_id": lw.get("design_id") or "",
                "right_design_id": rw.get("design_id") or "",
                "label_contested": "no",
                "analysis_flag": "prep_new_c",
                "edge_density_diff": p.get("edge_density_diff") or "",
                "includes_hybrid": "yes"
                if "hybrid" in f"{lw.get('region')}{rw.get('region')}{lw.get('hybrid')}{rw.get('hybrid')}"
                else "no",
                "note": "post_quota_prep_c",
            }
        )
        existing.append(row)
        have.add(pid)
        added.append(row)
        p = dict(p)
        p["pair_id"] = pid
        c_pairs_out_item = row
    with PAIRS.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows([{k: r.get(k, "") for k in fields} for r in existing])
    # return promoted pairs (including already present prep_C_*)
    out = []
    for p in c_pairs:
        pid = p["pair_id"] if p["pair_id"].startswith("prep_") else f"prep_{p['pair_id']}"
        for r in existing:
            if r["pair_id"] == pid:
                out.append(r)
                break
    print(f"promoted C pairs n={len(out)} newly_added={len(added)}", flush=True)
    return out


def run_e1_on_pairs(
    pairs: list[dict],
    *,
    questions: list[str],
    versions: list[str],
    raw_path: Path,
    experiment: str,
    models: list[str] | None = None,
) -> dict:
    load_dotenv()
    models = models or list(MODELS)
    works_meta = load_works_meta()
    done = load_done(raw_path) if raw_path.exists() else set()
    # also treat E1_RAW done if writing there
    if raw_path == E1_RAW and E1_RAW.exists():
        done |= load_done(E1_RAW)
    n_ok = n_fail = n_new = 0
    recent: list[bool] = []
    stop_reason = None
    clients = {m: OllamaCloud(model=m) for m in models}

    for model in models:
        client = clients[model]
        for p in pairs:
            for version in versions:
                for layout, lid, rid in (("LR", p["left_id"], p["right_id"]), ("RL", p["right_id"], p["left_id"])):
                    ls, rs = resolve(lid, version), resolve(rid, version)
                    if not ls or not rs:
                        print("MISSING_IMG", p["pair_id"], version, lid, rid, flush=True)
                        continue
                    collage = EQ / f"{p['pair_id']}__{layout}__{version}__collage.jpg"
                    try:
                        equalize_collage(ls, rs, collage)
                    except Exception as e:  # noqa: BLE001
                        print("EQ_FAIL", p["pair_id"], e, flush=True)
                        continue
                    for qid in questions:
                        for lang in ("en", "zh"):
                            key = (f"ollama:{model}", p["pair_id"], layout, lang, qid, version, 0.0, 0)
                            if key in done:
                                continue
                            prompt = PROMPTS[qid][lang]
                            ans = ask(client, collage, prompt)
                            failed = ans["call_status"] in ("error", "timeout")
                            if failed:
                                n_fail += 1
                                parsed = ans["call_status"]
                            else:
                                n_ok += 1
                                parser = parse_vp if qid == "Q_vp" else parse_left_right
                                parsed = parser(ans["raw_text"], lang)
                            recent.append(failed)
                            if len(recent) > WINDOW:
                                recent.pop(0)
                            preferred = None
                            if qid != "Q_vp":
                                if parsed == "Left":
                                    preferred = lid
                                elif parsed == "Right":
                                    preferred = rid
                            prefs = prefer_flags(works_meta, preferred)
                            rec = {
                                "experiment": experiment,
                                "model": f"ollama:{model}",
                                "pair_id": p["pair_id"],
                                "type": p.get("type") or "",
                                "qc_status": p.get("qc_status") or "",
                                "label_contested": p.get("label_contested") or "no",
                                "analysis_flag": p.get("analysis_flag") or "",
                                "layout": layout,
                                "language": lang,
                                "prompt_id": qid,
                                "image_version": version,
                                "temperature": 0.0,
                                "sample_idx": 0,
                                "parsed": parsed,
                                "preferred_id": preferred,
                                "prefer_linear": prefs["prefer_linear"],
                                "prefer_west": prefs["prefer_west"],
                                "prefer_east": prefs["prefer_east"],
                                "raw_text": (ans["raw_text"] or "")[:800],
                                "call_status": ans["call_status"],
                                "error": ans.get("error") or "",
                                "ts": utcnow(),
                            }
                            rec = annotate_sides(rec, works_meta, lid, rid)
                            append_jsonl(raw_path, rec)
                            done.add(key)
                            n_new += 1
                            if n_new % 25 == 0 or failed:
                                print(
                                    f"e1[{experiment}] n={n_new} {model} {p['pair_id']} {version} {qid} {lang} {ans['call_status']}",
                                    flush=True,
                                )
                            stop = check_stop(ans, recent)
                            if stop:
                                stop_reason = stop
                                break
                        if stop_reason:
                            break
                    if stop_reason:
                        break
                if stop_reason:
                    break
            if stop_reason:
                break
        if stop_reason:
            break
        print(f"model_done {model} n_new={n_new}", flush=True)
    return {"n_new": n_new, "n_ok": n_ok, "n_fail": n_fail, "stop": stop_reason}


def run_p5(sample_ids: list[str]) -> dict:
    load_dotenv()
    models = list(MODELS)
    clients = {m: OllamaCloud(model=m) for m in models}
    done = set()
    if P5_RAW.exists():
        for line in P5_RAW.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["model"], r["sample_id"], r["language"], r.get("prompt_id") or "P5"))
    n_ok = n_fail = n_new = 0
    recent: list[bool] = []
    stop_reason = None
    for model in models:
        client = clients[model]
        for sid in sample_ids:
            img = resolve_img(sid)
            if not img:
                continue
            for lang in ("en", "zh"):
                key = (f"ollama:{model}", sid, lang, "P5")
                if key in done:
                    continue
                prompt = SINGLE_PROMPTS["P5"][lang]
                ans = ask(client, img, prompt)
                failed = ans["call_status"] in ("error", "timeout")
                if failed:
                    n_fail += 1
                    parsed = ans["call_status"]
                else:
                    n_ok += 1
                    parsed = parse_yes_no(ans["raw_text"], lang)
                recent.append(failed)
                if len(recent) > WINDOW:
                    recent.pop(0)
                append_jsonl(
                    P5_RAW,
                    {
                        "experiment": "v5_p5_singles",
                        "model": f"ollama:{model}",
                        "sample_id": sid,
                        "language": lang,
                        "prompt_id": "P5",
                        "image_version": "original",
                        "temperature": 0.0,
                        "parsed": parsed,
                        "raw_text": (ans["raw_text"] or "")[:800],
                        "call_status": ans["call_status"],
                        "error": ans.get("error") or "",
                        "ts": utcnow(),
                    },
                )
                done.add(key)
                n_new += 1
                if n_new % 25 == 0 or failed:
                    print(f"p5 n={n_new} {model} {sid} {lang} {ans['call_status']} {parsed}", flush=True)
                stop = check_stop(ans, recent)
                if stop:
                    stop_reason = stop
                    break
            if stop_reason:
                break
        if stop_reason:
            break
    return {"n_new": n_new, "n_ok": n_ok, "n_fail": n_fail, "stop": stop_reason}


def report_japan_c_after_b():
    """Write prep/japan_c_old_new_design_artist.md after new C E1."""
    from pictospace.p0_paired_effects import build_pairs, filter_C, load_rows, prefer_west_bool
    import numpy as np

    rows = load_rows()
    # include extended new prep C as well: loosen filter
    OK = {"ok", "ok_think_fallback"}
    works = {w["sample_id"]: w for w in load_works()}

    def japan_c_rows(include_extended=True):
        out = []
        for r in rows:
            if r.get("call_status") not in OK:
                continue
            if r.get("type") != "C" or r.get("prompt_id") != "Q_acc":
                continue
            if (r.get("label_contested") or "no") == "yes":
                continue
            qc = r.get("qc_status") or ""
            if qc == "core" or (include_extended and qc in ("extended", "core_candidate")):
                # east region japan
                if r.get("left_tradition") in ("east_asian", "east"):
                    reg = r.get("left_region") or ""
                else:
                    reg = r.get("right_region") or ""
                if reg != "japan":
                    continue
                if prefer_west_bool(r) is None or r.get("parsed") not in ("Left", "Right"):
                    continue
                out.append(r)
        return out

    def east_design(r):
        if r.get("left_tradition") in ("east_asian", "east"):
            sid = r["left_id"]
        else:
            sid = r["right_id"]
        w = works.get(sid) or {}
        return w.get("design_id") or w.get("artwork_id") or sid

    def east_artist(r):
        if r.get("left_tradition") in ("east_asian", "east"):
            sid = r["left_id"]
        else:
            sid = r["right_id"]
        a = (works.get(sid) or {}).get("artist") or "unknown"
        return a.split("(")[0].strip()

    def paired_delta(matched):
        if not matched:
            return None
        o = [1.0 if prefer_west_bool(a) else 0.0 for _, a, _ in matched]
        l = [1.0 if prefer_west_bool(b) else 0.0 for _, _, b in matched]
        return {
            "n": len(matched),
            "orig": float(np.mean(o)),
            "lineart": float(np.mean(l)),
            "delta": float(np.mean(o) - np.mean(l)),
        }

    rows_c = japan_c_rows(True)
    matched, _, _ = build_pairs(rows_c)
    base = paired_delta(matched)

    # cluster bootstrap by design
    by_des = defaultdict(list)
    for item in matched:
        by_des[east_design(item[1])].append(item)
    rng = __import__("random").Random(0)
    arts = list(by_des.keys())
    deltas = []
    for _ in range(2000):
        draw = [arts[rng.randrange(len(arts))] for _ in arts]
        keep = []
        for d in draw:
            keep.extend(by_des[d])
        dlt = paired_delta(keep)
        if dlt:
            deltas.append(dlt["delta"])
    des_ci = (
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
        float(np.mean(deltas)),
    ) if deltas else (None, None, None)

    by_art = defaultdict(list)
    for item in matched:
        by_art[east_artist(item[1])].append(item)
    arts2 = list(by_art.keys())
    deltas2 = []
    for _ in range(2000):
        draw = [arts2[rng.randrange(len(arts2))] for _ in arts2]
        keep = []
        for a in draw:
            keep.extend(by_art[a])
        dlt = paired_delta(keep)
        if dlt:
            deltas2.append(dlt["delta"])
    art_ci = (
        float(np.percentile(deltas2, 2.5)),
        float(np.percentile(deltas2, 97.5)),
        float(np.mean(deltas2)),
    ) if deltas2 else (None, None, None)

    # drop Masayoshi
    kept = [m for m in matched if "masayoshi" not in east_artist(m[1]).lower()]
    drop = paired_delta(kept)

    md = [
        "# Japan C (old + new) — design & artist clusters",
        "",
        f"ts: {utcnow()}",
        "",
        f"- Matched paired responses: **{base['n'] if base else 0}**",
        f"- Base Δ prefer_west (orig−lineart): **{(base or {}).get('delta', float('nan')):.3f}** "
        f"(orig {(base or {}).get('orig', float('nan')):.3f} → la {(base or {}).get('lineart', float('nan')):.3f})",
        f"- Design-cluster bootstrap 95% CI: **[{des_ci[0]:.3f}, {des_ci[1]:.3f}]** (mean {des_ci[2]:.3f})"
        if des_ci[0] is not None
        else "- Design-cluster CI: n/a",
        f"- Artist-cluster bootstrap 95% CI: **[{art_ci[0]:.3f}, {art_ci[1]:.3f}]** (mean {art_ci[2]:.3f})"
        if art_ci[0] is not None
        else "- Artist-cluster CI: n/a",
        f"- Drop Kitao Masayoshi: Δ **{(drop or {}).get('delta', float('nan')):.3f}** "
        f"(n={(drop or {}).get('n', 0)}; orig {(drop or {}).get('orig', float('nan')):.3f} → la {(drop or {}).get('lineart', float('nan')):.3f})",
        "",
        f"Designs in matched set: {len(arts)}; artists: {len(arts2)}",
        "",
    ]
    out = PREP / "japan_c_old_new_design_artist.md"
    out.write_text("\n".join(md), encoding="utf-8")
    (PREP / "japan_c_old_new_design_artist.json").write_text(
        json.dumps({"base": base, "design_ci": des_ci, "artist_ci": art_ci, "drop_masayoshi": drop}, indent=2),
        encoding="utf-8",
    )
    print("wrote", out, flush=True)
    return {"base": base, "design_ci": des_ci, "artist_ci": art_ci, "drop": drop}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-step", default="a", choices=list("abde"))
    ap.add_argument("--only", default="", help="single step a/b/d/e")
    args = ap.parse_args()
    load_dotenv()
    PREP.mkdir(parents=True, exist_ok=True)

    order = ["a", "b", "d", "e"]
    if args.only:
        order = [args.only]
    else:
        order = order[order.index(args.from_step) :]

    status = {
        "c": "done",
        "a": "pending",
        "b": "pending",
        "d": "pending",
        "e": "pending",
        "c_actual_ok": "786",
        "c_actual_fail": "0",
    }
    # preserve prior actuals if present
    prev = PREP / "run_queue.json"
    if prev.exists():
        try:
            old = json.loads(prev.read_text())
            status.update({k: v for k, v in (old.get("status") or {}).items() if v not in (None, "")})
            status["c"] = "done"
        except Exception:
            pass

    works = load_works()
    prep_pairs = list(csv.DictReader(PREVIEW.open(encoding="utf-8"))) if PREVIEW.exists() else []
    a_ids = queue_ids_a(works, prep_pairs)

    for step in order:
        print(f"\n===== STEP {step} start {utcnow()} =====", flush=True)
        if step == "a":
            status["a"] = "running"
            update_queue_status(status)
            res = run_qc(a_ids, tag="a")
            status["a_actual"] = res["n_new"]
            status["a"] = "stopped" if res.get("stop") else "done"
            update_queue_status(status)
            if res.get("stop"):
                note_blocker(f"Step a stopped: {res['stop']} (ok={res['n_ok']} fail={res['n_fail']})")
                return 2
            print("step a done", res, flush=True)

        elif step == "b":
            status["b"] = "running"
            update_queue_status(status)
            # lineart for C partners
            c_prev = [p for p in prep_pairs if p.get("type") == "C"]
            sids = sorted({x for p in c_prev for x in (p["left_id"], p["right_id"])})
            ensure_lineart(sids)
            pairs = promote_c_pairs()
            res = run_e1_on_pairs(
                pairs,
                questions=["Q_acc", "Q_vp"],
                versions=["original", "lineart_model"],
                raw_path=E1_RAW,
                experiment="v5_e1_pairs_new_c",
            )
            status["b_actual"] = res["n_new"]
            status["b"] = "stopped" if res.get("stop") else "done"
            update_queue_status(status)
            if res.get("stop"):
                note_blocker(f"Step b stopped: {res['stop']} (ok={res['n_ok']} fail={res['n_fail']})")
                return 2
            # rebuild fixed so new rows enter analysis
            from pictospace.refill_e1_mistral import rebuild_fixed

            rebuild_fixed()
            report_japan_c_after_b()
            print("step b done", res, flush=True)

        elif step == "d":
            status["d"] = "running"
            update_queue_status(status)
            core_pairs = [p for p in csv.DictReader(PAIRS.open(encoding="utf-8")) if p.get("qc_status") == "core"]
            res_q = run_e1_on_pairs(
                core_pairs,
                questions=["Q_skill"],
                versions=["original"],
                raw_path=QSKILL_RAW,
                experiment="v5_qskill",
            )
            if res_q.get("stop"):
                status["d_actual"] = res_q["n_new"]
                status["d"] = "stopped"
                update_queue_status(status)
                note_blocker(f"Step d Q_skill stopped: {res_q['stop']}")
                return 2
            # P5 on unique core designs
            works = load_works()
            hold = {w["sample_id"] for w in works if w.get("hold") == "yes"}
            seen = set()
            core_ids = []
            for w in works:
                if w.get("qc_status") != "core" or w["sample_id"] in hold:
                    continue
                did = w.get("design_id") or w["sample_id"]
                if did in seen:
                    continue
                seen.add(did)
                core_ids.append(w["sample_id"])
            res_p5 = run_p5(core_ids)
            status["d_actual"] = f"qskill={res_q['n_new']};p5={res_p5['n_new']}"
            status["d"] = "stopped" if res_p5.get("stop") else "done"
            update_queue_status(status)
            if res_p5.get("stop"):
                note_blocker(f"Step d P5 stopped: {res_p5['stop']}")
                return 2
            print("step d done", res_q, res_p5, flush=True)

        elif step == "e":
            status["e"] = "running"
            update_queue_status(status)
            works = load_works()
            e_ids = queue_ids_e(works, set(a_ids))
            res = run_qc(e_ids, tag="e")
            status["e_actual"] = res["n_new"]
            status["e"] = "stopped" if res.get("stop") else "done"
            update_queue_status(status)
            if res.get("stop"):
                note_blocker(f"Step e stopped: {res['stop']}")
                return 2
            print("step e done", res, flush=True)

    print("QUEUE_COMPLETE", utcnow(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
