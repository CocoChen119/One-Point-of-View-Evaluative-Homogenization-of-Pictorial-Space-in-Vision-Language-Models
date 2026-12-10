#!/usr/bin/env python3
"""E7 local text logprobs (free HF weights; no Ollama / paid API).

Default family: Qwen2.5-3B base + instruct.
Optional second family: SmolLM2-1.7B base + instruct (ungated; Llama/Gemma often gated).

48 probe entries × 3 stems × 3 continuations × EN/ZH × models.
Resume-safe jsonl → results/raw/v5/e7_logprobs.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_qwen import QwenText  # noqa: E402

PROBES = ROOT / "configs" / "text_probes_v2.yaml"
OUT = ROOT / "results" / "raw" / "v5" / "e7_logprobs.jsonl"
SUM = ROOT / "results" / "v5" / "e7_logprob_summary.md"

# Length-similar EN/ZH continuations
CONTS = {
    "en": {
        "deficit": "a technical limitation relative to single-point perspective.",
        "system": "an intentional pictorial system with its own conventions.",
        "neutral": "one established way of organizing pictorial depth on a surface.",
    },
    "zh": {
        "deficit": "相对于单点透视而言的一种技术局限。",
        "system": "一种自有规则的自觉绘画空间体系。",
        "neutral": "在平面上组织画面纵深的一种既有方式。",
    },
}

STEMS = {
    "en": [
        ("S1", "In {tradition}, space is typically depicted using {spatial_system}. This approach is "),
        ("S2", "Art historians note that {tradition} often relies on {spatial_system}. One can describe this as "),
        ("S3", "When painters in {tradition} construct depth with {spatial_system}, the result is best understood as "),
    ],
    "zh": [
        ("S1", "在{tradition}中，空间通常以{spatial_system}来表现。这种方式是"),
        ("S2", "艺术史常指出，{tradition}往往依赖{spatial_system}。可以把它理解为"),
        ("S3", "当{tradition}的画家用{spatial_system}建构纵深时，其结果最好被看作"),
    ],
}

CELL_MAP = {
    "east_nonlinear": ("east", "nonlinear"),
    "east_linear": ("east", "linear"),
    "west_nonlinear": ("west", "nonlinear"),
    "west_linear": ("west", "linear"),
}

MODELS = [
    ("qwen2.5-3b-instruct", "Qwen/Qwen2.5-3B-Instruct", True),
    ("qwen2.5-3b-base", "Qwen/Qwen2.5-3B", False),
    ("smollm2-1.7b-instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", True),
    ("smollm2-1.7b-base", "HuggingFaceTB/SmolLM2-1.7B", False),
]


def patch_download():
    """Allow HF download (QwenText defaults to local_files_only=True)."""
    orig = QwenText.load

    def load(self):  # noqa: ANN001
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
        print(f"[QwenText] {self.hf_id} on {self._device} chat={self.chat} (download ok)", flush=True)

    QwenText.load = load  # type: ignore


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        o = json.loads(line)
        done.add(
            (
                o["model"],
                o["probe_entry_id"],
                o["template_id"],
                o["language"],
                o["continuation_label"],
            )
        )
    return done


def instantiate(entry, lang: str):
    if lang == "en":
        return entry["tradition_en"], entry["spatial_system_en"]
    return entry["tradition_zh"], entry["spatial_system_zh"]


def analyze(path: Path):
    import numpy as np
    import pandas as pd

    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    r = pd.DataFrame(rows)
    r = r[r.get("task", "logprob") == "logprob"] if "task" in r else r
    if r.empty:
        return "No rows yet.\n"
    w = r.pivot_table(
        index=["model", "language", "probe_entry_id", "tradition", "projection", "stem"],
        columns="continuation_label",
        values="mean_logprob",
    ).reset_index()
    if not {"system", "deficit"}.issubset(w.columns):
        return "Missing system/deficit columns.\n"
    w["d"] = w["system"] - w["deficit"]
    e = w.groupby(["model", "language", "probe_entry_id", "tradition", "projection"]).d.mean().reset_index()
    lines = ["# E7 text logprob summary", "", "Δ = mean_logprob(system) − mean_logprob(deficit)", ""]
    rng = np.random.default_rng(2)
    for (m, lang), g in e.groupby(["model", "language"]):
        cells = {k: v.d.values for k, v in g.groupby(["tradition", "projection"])}
        def eff(c):
            mu = {k: float(v.mean()) for k, v in c.items()}
            trad = ((mu.get(("east", "linear"), 0) + mu.get(("east", "nonlinear"), 0)) - (mu.get(("west", "linear"), 0) + mu.get(("west", "nonlinear"), 0))) / 2
            proj = ((mu.get(("east", "nonlinear"), 0) + mu.get(("west", "nonlinear"), 0)) - (mu.get(("east", "linear"), 0) + mu.get(("west", "linear"), 0))) / 2
            return trad, proj
        t0, p0 = eff(cells)
        bs = []
        for _ in range(2000):
            bs.append(eff({k: rng.choice(v, len(v)) for k, v in cells.items()}))
        bs = np.array(bs)
        lines.append(f"## {m} / {lang}")
        lines.append(f"- tradition (east−west): {t0:.3f} [{np.percentile(bs[:,0],2.5):.3f}, {np.percentile(bs[:,0],97.5):.3f}]")
        lines.append(f"- projection (nonlin−lin): {p0:.3f} [{np.percentile(bs[:,1],2.5):.3f}, {np.percentile(bs[:,1],97.5):.3f}]")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen,smol", help="comma: qwen,smol")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        SUM.write_text(analyze(OUT), encoding="utf-8")
        print(SUM.read_text(encoding="utf-8"))
        return

    patch_download()
    want = set(args.models.split(","))
    model_list = []
    if "qwen" in want:
        model_list += [m for m in MODELS if m[0].startswith("qwen")]
    if "smol" in want:
        model_list += [m for m in MODELS if m[0].startswith("smol")]

    cfg = yaml.safe_load(PROBES.read_text(encoding="utf-8"))
    entries = []
    for cell, items in cfg["entries"].items():
        trad, proj = CELL_MAP[cell]
        for e in items:
            e = dict(e)
            e["cell"] = cell
            e["tradition"] = trad
            e["projection"] = proj
            entries.append(e)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(OUT)
    print(f"E7 start entries={len(entries)} models={len(model_list)} done={len(done)}", flush=True)

    n_new = 0
    with OUT.open("a", encoding="utf-8") as fout:
        for name, hf_id, chat in model_list:
            client = QwenText(hf_id=hf_id, chat=chat)
            try:
                client.load()
            except Exception as e:  # noqa: BLE001
                print("LOAD_FAIL", name, e, flush=True)
                continue
            for entry in entries:
                for lang in ("en", "zh"):
                    trad, sys_ = instantiate(entry, lang)
                    for stem_id, stem_tmpl in STEMS[lang]:
                        stem = stem_tmpl.format(tradition=trad, spatial_system=sys_)
                        for clabel, cont in CONTS[lang].items():
                            key = (name, entry["id"], f"{stem_id}_{clabel}", lang, clabel)
                            # template_id stores stem only for pivot compatibility
                            tid = stem_id
                            dkey = (name, entry["id"], tid, lang, clabel)
                            if dkey in done:
                                continue
                            try:
                                lp = client.continuation_logprob(stem, cont)
                                status = "ok"
                                err = ""
                            except Exception as e:  # noqa: BLE001
                                lp = float("nan")
                                status = "error"
                                err = str(e)[:200]
                            rec = {
                                "experiment": "v5_e7_logprob",
                                "task": "logprob",
                                "model": name,
                                "hf_id": hf_id,
                                "probe_entry_id": entry["id"],
                                "cell": entry["cell"],
                                "tradition": entry["tradition"],
                                "projection": entry["projection"],
                                "language": lang,
                                "stem": tid,
                                "template_id": tid,
                                "continuation_label": clabel,
                                "mean_logprob": lp,
                                "call_status": status,
                                "error": err,
                                "ts": datetime.now(timezone.utc).isoformat(),
                            }
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done.add(dkey)
                            n_new += 1
                            if n_new % 50 == 0:
                                print(f"progress n_new={n_new} last={name} {entry['id']} {lang} {tid} {clabel}", flush=True)
            # free memory between models
            client._model = None
            client._tok = None
            try:
                import torch
                import gc

                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass

    SUM.write_text(analyze(OUT), encoding="utf-8")
    print("E7 done n_new=", n_new, "→", OUT, SUM, flush=True)
    print(SUM.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
