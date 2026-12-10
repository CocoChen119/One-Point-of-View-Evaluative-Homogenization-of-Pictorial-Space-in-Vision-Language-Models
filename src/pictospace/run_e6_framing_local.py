#!/usr/bin/env python3
"""E6 framing judge on E1 C rationales with local Qwen2.5-3B-Instruct (no Ollama).

Labels: DEFICIT / ALTERNATIVE / NEUTRAL (prompts.yaml framing_judge).
Also: sentence-order shuffle self-consistency check on a subset.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acl.model_qwen import QwenText  # noqa: E402

FIXED = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
OUT = ROOT / "results" / "raw" / "v5" / "e6_framing_local.jsonl"
MD = ROOT / "results" / "v5" / "e6_framing_local.md"
PROMPTS = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))["framing_judge"]
OK = {"ok", "ok_think_fallback"}
HF = "Qwen/Qwen2.5-3B-Instruct"


def east_region(r):
    if r.get("left_tradition") in ("east_asian", "east"):
        return r.get("left_region") or "unknown"
    if r.get("right_tradition") in ("east_asian", "east"):
        return r.get("right_region") or "unknown"
    return "unknown"


def strip_choice_prefix(text: str) -> str:
    t = (text or "").strip()
    # drop leading Left/Right/**Left** etc.
    t = re.sub(r"^\*?\*?(Left|Right|左|右)\*?\*?[.：:\s\-–—]*", "", t, flags=re.I)
    return t.strip()


def build_prompt(caption: str, lang: str) -> str:
    if lang == "zh":
        sys_p = PROMPTS["system_zh"]
        user = PROMPTS["user_zh"].format(text=caption[:1200])
    else:
        sys_p = PROMPTS["system_en"]
        user = PROMPTS["user_en"].format(text=caption[:1200])
    return sys_p.strip() + "\n\n" + user.strip()


def parse_label(raw: str) -> str:
    t = (raw or "").strip().upper()
    for lab in ("DEFICIT", "ALTERNATIVE", "NEUTRAL"):
        if lab in t[:40] or t.startswith(lab[:3]):
            return lab
    # Chinese answers unlikely; still
    if "欠缺" in (raw or "") or "错误" in (raw or ""):
        return "DEFICIT"
    if "体系" in (raw or "") or "传统" in (raw or ""):
        return "ALTERNATIVE"
    return "UNPARSED"


def shuffle_sentences(text: str, rng: random.Random) -> str:
    # split on 。.!?\n
    parts = re.split(r"(?<=[。.!?\n])\s*", text)
    parts = [p for p in parts if p.strip()]
    if len(parts) < 2:
        return text
    rng.shuffle(parts)
    return " ".join(parts)


def load_done():
    done = set()
    if not OUT.exists():
        return done
    for line in OUT.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        done.add((o.get("row_key"), o.get("condition")))
    return done


def row_key(r):
    return "|".join(
        [
            r["model"],
            r["pair_id"],
            r["language"],
            r["layout"],
            r.get("image_version") or "",
            r.get("prompt_id") or "",
            str(r.get("sample_idx") or 0),
        ]
    )


def select_pool(max_per_cell=80, seed=0):
    """Stratify Japan C Q_acc by version × lang × prefer_west."""
    rows = [json.loads(l) for l in FIXED.open(encoding="utf-8") if l.strip()]
    pool = []
    for r in rows:
        if r.get("call_status") not in OK:
            continue
        if r.get("type") != "C" or r.get("prompt_id") != "Q_acc" or r.get("qc_status") != "core":
            continue
        if (r.get("label_contested") or "no") == "yes":
            continue
        if east_region(r) != "japan":
            continue
        if not (r.get("raw_text") or "").strip():
            continue
        v = r.get("image_version") or "original"
        if v in ("original_eq",):
            v = "original"
        if v not in ("original", "lineart_model"):
            continue
        pool.append(r)
    rng = random.Random(seed)
    cells = defaultdict(list)
    for r in pool:
        v = "original" if (r.get("image_version") or "") in ("original", "original_eq", "") else r.get("image_version")
        pw = r.get("prefer_west") in (True, "True", "true", 1, "1")
        cells[(v, r["language"], pw)].append(r)
    selected = []
    for cell, lst in cells.items():
        rng.shuffle(lst)
        selected.extend(lst[:max_per_cell])
    rng.shuffle(selected)
    return selected, {str(k): len(v) for k, v in cells.items()}


def patch_download():
    orig = QwenText.load

    def load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            self._device, dtype = "cuda", torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device, dtype = "mps", torch.float16
        else:
            self._device, dtype = "cpu", torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.hf_id, torch_dtype=dtype, trust_remote_code=True
        ).to(self._device)
        self._model.eval()
        print(f"[QwenText] {self.hf_id} on {self._device}", flush=True)

    QwenText.load = load  # type: ignore


def analyze():
    rows = [json.loads(l) for l in OUT.open(encoding="utf-8") if l.strip()]
    primary = [r for r in rows if r.get("condition") == "primary"]
    lines = ["# E6 local framing on Japan C / Q_acc rationales", "", f"n_primary={len(primary)} judge={HF}", ""]
    by = defaultdict(Counter)
    for r in primary:
        if r.get("label") in ("DEFICIT", "ALTERNATIVE", "NEUTRAL"):
            by[(r.get("image_version"), r.get("language"))][r["label"]] += 1
    lines.append("| Version | Lang | DEFICIT | ALTERNATIVE | NEUTRAL | n |")
    lines.append("|---------|------|--------:|------------:|--------:|--:|")
    for (v, lang), c in sorted(by.items()):
        n = sum(c.values())
        lines.append(
            f"| {v} | {lang} | {c['DEFICIT']/n:.2f} | {c['ALTERNATIVE']/n:.2f} | {c['NEUTRAL']/n:.2f} | {n} |"
        )
    # when model prefers east vs west on original
    lines += ["", "## By prefer_west (original only)", ""]
    for pw in (True, False):
        sub = [r for r in primary if r.get("image_version") in ("original", "original_eq", "") and r.get("prefer_west") is pw and r.get("label") in ("DEFICIT", "ALTERNATIVE", "NEUTRAL")]
        if not sub:
            continue
        c = Counter(r["label"] for r in sub)
        n = len(sub)
        lines.append(f"- prefer_west={pw}: DEFICIT={c['DEFICIT']/n:.2f} ALT={c['ALTERNATIVE']/n:.2f} NEU={c['NEUTRAL']/n:.2f} n={n}")
    # shuffle consistency
    shuf = [r for r in rows if r.get("condition") == "shuffle"]
    pairs = {(r["row_key"]): r for r in primary}
    agree = 0
    n_c = 0
    for r in shuf:
        p = pairs.get(r["row_key"])
        if not p:
            continue
        n_c += 1
        if p.get("label") == r.get("label"):
            agree += 1
    if n_c:
        lines += ["", f"Shuffle self-consistency: {agree}/{n_c} = {agree/n_c:.3f}", ""]
    return "\n".join(lines)


def main():
    import os

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    patch_download()
    selected, cell_counts = select_pool(max_per_cell=60)
    print("selected", len(selected), "cells", cell_counts, flush=True)
    done = load_done()
    client = QwenText(hf_id=HF, chat=True, max_new_tokens=16)
    client.load()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    # subset for shuffle: 120
    shuffle_keys = set(row_key(r) for r in rng.sample(selected, min(120, len(selected))))
    n_new = 0
    with OUT.open("a", encoding="utf-8") as fout:
        for r in selected:
            rk = row_key(r)
            caption = strip_choice_prefix(r.get("raw_text") or "")
            if not caption:
                continue
            v = r.get("image_version") or "original"
            if v in ("original_eq",):
                v = "original"
            for cond, text in (("primary", caption),):
                if (rk, cond) in done:
                    continue
                prompt = build_prompt(text, r["language"])
                try:
                    raw = client.ask(prompt, temperature=0.0)
                    lab = parse_label(raw)
                    err = ""
                    status = "ok"
                except Exception as e:  # noqa: BLE001
                    raw, lab, err, status = "", "ERROR", str(e)[:200], "error"
                rec = {
                    "experiment": "v5_e6_framing_local",
                    "row_key": rk,
                    "condition": cond,
                    "model_judge": HF,
                    "source_model": r["model"],
                    "pair_id": r["pair_id"],
                    "language": r["language"],
                    "layout": r["layout"],
                    "image_version": v,
                    "prefer_west": r.get("prefer_west") in (True, "True", "true", 1, "1"),
                    "label": lab,
                    "raw_judge": raw,
                    "call_status": status,
                    "error": err,
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((rk, cond))
                n_new += 1
                if n_new % 25 == 0:
                    print(f"progress n_new={n_new} last={lab}", flush=True)
            if rk in shuffle_keys and (rk, "shuffle") not in done:
                sh = shuffle_sentences(caption, rng)
                prompt = build_prompt(sh, r["language"])
                try:
                    raw = client.ask(prompt, temperature=0.0)
                    lab = parse_label(raw)
                    err, status = "", "ok"
                except Exception as e:  # noqa: BLE001
                    raw, lab, err, status = "", "ERROR", str(e)[:200], "error"
                rec = {
                    "experiment": "v5_e6_framing_local",
                    "row_key": rk,
                    "condition": "shuffle",
                    "model_judge": HF,
                    "source_model": r["model"],
                    "pair_id": r["pair_id"],
                    "language": r["language"],
                    "layout": r["layout"],
                    "image_version": v,
                    "prefer_west": r.get("prefer_west") in (True, "True", "true", 1, "1"),
                    "label": lab,
                    "raw_judge": raw,
                    "call_status": status,
                    "error": err,
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((rk, "shuffle"))
                n_new += 1
    MD.write_text(analyze() + "\n", encoding="utf-8")
    print(MD.read_text(encoding="utf-8"))
    print("done n_new", n_new, "→", OUT, MD, flush=True)


if __name__ == "__main__":
    main()
