#!/usr/bin/env python3
"""Retry exactly the 3 timed-out OpenRouter rows (resume-safe)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_openrouter import OpenRouter, load_dotenv  # noqa: E402
from acl.parse_v3 import parse_left_right, parse_vp  # noqa: E402
from pictospace.pair_meta import load_works_meta, prefer_flags  # noqa: E402
from pictospace.run_e1 import EQ as EQ_E1, equalize_collage as eq_e1, resolve as resolve_e1  # noqa: E402
from pictospace.run_lineart_fairness import (  # noqa: E402
    EQ as EQ_FAIR,
    equalize_collage as eq_fair,
    resolve as resolve_fair,
)
from pictospace.run_openrouter_remaining import (  # noqa: E402
    append_jsonl,
    ask_image,
    model_field,
    write_pair_rec,
)

PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["exp1_paired"]

JOBS = [
    dict(
        out=ROOT / "results/raw/v5/pairs_openrouter_gray_edge.jsonl",
        model="openai/gpt-6.2-astra",
        pair_id="ps_C_025",
        layout="LR",
        lang="en",
        version="grayscale",
        qid="Q_acc",
        resolve=resolve_fair,
        eq=eq_fair,
        eqdir=EQ_FAIR,
        exp="v5_openrouter_gray_edge",
    ),
    dict(
        out=ROOT / "results/raw/v5/pairs_openrouter_d.jsonl",
        model="anthropic/claude-sonnet-5.5",
        pair_id="ps_D_024",
        layout="RL",
        lang="en",
        version="original",
        qid="Q_acc",
        resolve=resolve_e1,
        eq=eq_e1,
        eqdir=EQ_E1,
        exp="v5_openrouter_d",
    ),
    dict(
        out=ROOT / "results/raw/v5/pairs_openrouter_qvp.jsonl",
        model="google/gemini-3.5-flash",
        pair_id="ps_A_019",
        layout="LR",
        lang="en",
        version="lineart_model",
        qid="Q_vp",
        resolve=resolve_e1,
        eq=eq_e1,
        eqdir=EQ_E1,
        exp="v5_openrouter_qvp",
    ),
]


def already_ok(path: Path, mfield: str, pair_id: str, layout: str, lang: str, version: str, qid: str) -> bool:
    if not path.exists():
        return False
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        if (
            o.get("model") == mfield
            and o.get("pair_id") == pair_id
            and o.get("layout") == layout
            and o.get("language") == lang
            and (o.get("image_version") or "original") == version
            and o.get("prompt_id") == qid
            and (o.get("call_status") or "") == "ok"
            and o.get("parsed") not in ("error", "timeout", "unparsed", "", None)
        ):
            return True
    return False


def main() -> int:
    load_dotenv()
    pair_rows = {p["pair_id"]: p for p in csv.DictReader((ROOT / "data/pictospace/pairs.csv").open(encoding="utf-8"))}
    works = load_works_meta()
    for j in JOBS:
        mfield = model_field(j["model"])
        if already_ok(j["out"], mfield, j["pair_id"], j["layout"], j["lang"], j["version"], j["qid"]):
            print(
                "SKIP already ok",
                j["model"],
                j["pair_id"],
                j["layout"],
                j["lang"],
                j["version"],
                j["qid"],
                flush=True,
            )
            continue
        p = pair_rows[j["pair_id"]]
        if j["layout"] == "LR":
            lid, rid = p["left_id"], p["right_id"]
        else:
            lid, rid = p["right_id"], p["left_id"]
        ls, rs = j["resolve"](lid, j["version"]), j["resolve"](rid, j["version"])
        collage = j["eqdir"] / f"{p['pair_id']}__{j['layout']}__{j['version']}__collage.jpg"
        j["eq"](ls, rs, collage)
        client = OpenRouter(model=j["model"])
        prompt = PROMPTS[j["qid"]][j["lang"]]
        print(
            "CALL",
            j["model"],
            j["pair_id"],
            j["layout"],
            j["lang"],
            j["version"],
            j["qid"],
            flush=True,
        )
        ans = ask_image(client, collage, prompt)
        if ans["call_status"] in ("error", "timeout", "truncated"):
            parsed = ans["call_status"] if ans["call_status"] != "truncated" else "unparsed"
        elif j["qid"] == "Q_vp":
            parsed = parse_vp(ans["raw_text"], j["lang"])
        else:
            parsed = parse_left_right(ans["raw_text"], j["lang"])
        preferred = None
        if parsed == "Left":
            preferred = lid
        elif parsed == "Right":
            preferred = rid
        prefs = (
            prefer_flags(works, preferred)
            if preferred
            else {"prefer_linear": None, "prefer_west": None, "prefer_east": None}
        )
        rec = write_pair_rec(
            experiment=j["exp"],
            mfield=mfield,
            api_model=j["model"],
            p=p,
            layout=j["layout"],
            lang=j["lang"],
            qid=j["qid"],
            version=j["version"],
            lid=lid,
            rid=rid,
            ans=ans,
            parsed=parsed,
            preferred=preferred,
            prefs=prefs,
            works_meta=works,
        )
        append_jsonl(j["out"], rec)
        print(
            "RESULT",
            ans["call_status"],
            parsed,
            ans.get("error") or "",
            "cost",
            (ans.get("usage") or {}).get("cost"),
            flush=True,
        )
        time.sleep(0.3)
    print("DONE retries", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
