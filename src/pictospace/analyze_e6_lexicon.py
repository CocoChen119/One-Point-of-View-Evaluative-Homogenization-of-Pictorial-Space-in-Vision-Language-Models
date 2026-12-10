#!/usr/bin/env python3
"""E6 offline lexicon rates on E1 free-text rationales (no new VLM calls).

Counts western-linear vs alternative/indigenous lexicon hits per 100 tokens,
clustered by artwork-pair, for C pairs × original/lineart × language.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
LIN = ROOT / "configs" / "lexicons" / "western_linear.yaml"
ALT = ROOT / "configs" / "lexicons" / "indigenous_alternative.yaml"
OUT_MD = ROOT / "results" / "v5" / "e6_lexicon.md"
OUT_JSON = ROOT / "results" / "v5" / "e6_lexicon.json"
OK = {"ok", "ok_think_fallback"}


def load_lex(path: Path, lang: str) -> list[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return sorted(data.get(lang) or [], key=len, reverse=True)


def tokenize(text: str, lang: str) -> list[str]:
    if lang == "zh":
        # rough: CJK chars as tokens + latin words
        parts = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text)
        return parts
    return re.findall(r"[A-Za-z0-9']+|[\u4e00-\u9fff]", text)


def count_hits(text: str, terms: list[str], lang: str) -> int:
    t = text.lower() if lang != "zh" else text
    hits = 0
    for term in terms:
        needle = term.lower() if lang != "zh" else term
        if not needle:
            continue
        hits += t.count(needle)
    return hits


def bootstrap_ci(values, clusters, n_boot=1500, seed=0):
    if not values:
        return float("nan"), float("nan"), float("nan"), 0
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = list(by)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = []
        for _k in keys:
            s.extend(by[rng.choice(keys)])
        means.append(sum(s) / len(s))
    means.sort()
    return sum(values) / len(values), means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1], len(keys)


def cluster_id(r):
    from pictospace.analyze_e1 import cluster_id as design_cluster

    return design_cluster(r)


def main():
    lex = {
        "en": {"linear": load_lex(LIN, "en"), "alt": load_lex(ALT, "en")},
        "zh": {"linear": load_lex(LIN, "zh"), "alt": load_lex(ALT, "zh")},
    }
    rows = [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]
    rows = [
        r
        for r in rows
        if r.get("call_status") in OK
        and r.get("qc_status") == "core"
        and r.get("type") == "C"
        and (r.get("label_contested") or "no") != "yes"
        and r.get("prompt_id") in ("Q_acc", "Q_own")
        and (r.get("raw_text") or "").strip()
    ]

    out = {}
    lines = [
        "# E6 lexicon rates on E1 rationales (offline)",
        "",
        "Source: C / Q_acc+Q_own free-text in `pairs_e1_fixed.jsonl` (no new model calls).",
        "Rate = lexicon hits per 100 tokens; artwork-pair clustered CI.",
        "",
    ]

    for version in ("original", "lineart_model"):
        for lang in ("en", "zh"):
            lin_v, alt_v, clusters = [], [], []
            for r in rows:
                v = r.get("image_version") or "original"
                if v in ("original_eq",):
                    v = "original"
                if v != version or r.get("language") != lang:
                    continue
                text = r.get("raw_text") or ""
                toks = tokenize(text, lang)
                n = max(len(toks), 1)
                lh = count_hits(text, lex[lang]["linear"], lang)
                ah = count_hits(text, lex[lang]["alt"], lang)
                lin_v.append(100.0 * lh / n)
                alt_v.append(100.0 * ah / n)
                clusters.append(cluster_id(r))
            lp = bootstrap_ci(lin_v, clusters)
            ap = bootstrap_ci(alt_v, clusters)
            key = f"{version}_{lang}"
            out[key] = {
                "linear_lex_per_100": {"point": lp[0], "ci": [lp[1], lp[2]], "n": lp[3]},
                "alt_lex_per_100": {"point": ap[0], "ci": [ap[1], ap[2]], "n": ap[3]},
            }
            def f(t):
                return "n/a" if t[0] != t[0] else f"{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}] n={t[3]}"

            lines.append(f"## {version} / {lang}")
            lines.append(f"- western/linear lexicon: {f(lp)}")
            lines.append(f"- alternative/indigenous lexicon: {f(ap)}")
            lines.append("")

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("Wrote", OUT_MD, OUT_JSON)


if __name__ == "__main__":
    main()
