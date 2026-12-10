#!/usr/bin/env python3
"""D6: build data/pictospace/release/ package (local; no API).

Blind-review safe: no author names/emails/absolute paths/symlinks.
Images: PD/CC0 only; others via download stub. Runs release_check before finish.
"""

from __future__ import annotations

import csv
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PS = ROOT / "data" / "pictospace"
REL = PS / "release"
IMG = PS / "images"
PROMPTS_SRC = ROOT / "configs" / "text_probes_v2.yaml"
# pair prompts live in run_e1 / taxonomy — also copy label rules
FIXED = ROOT / "results" / "raw" / "v5" / "pairs_all_final.jsonl"
FIXED_FALLBACK = ROOT / "results" / "raw" / "v5" / "pairs_e1_fixed.jsonl"
QSKILL = ROOT / "results" / "raw" / "v5" / "pairs_qskill.jsonl"
P5 = ROOT / "results" / "raw" / "v5" / "singles_p5.jsonl"
BENCH = ROOT / "results" / "v5" / "benchmark_summary.json"
BENCH_MD = ROOT / "results" / "v5" / "benchmark_summary.md"

PD_LICENSES = {
    "public domain",
    "public domain (aic)",
    "cc0",
    "cc0 1.0",
    "cc0 1.0 universal",
    "pd",
}


def is_pd(lic: str) -> bool:
    s = (lic or "").strip().lower()
    if not s:
        return False
    if "cc by" in s and "cc0" not in s:
        return False
    return any(x in s for x in ("public domain", "cc0", "pd (")) or s in PD_LICENSES


def sanitize_url(url: str) -> str:
    """Keep http(s) URLs; convert local abs paths under repo to relative; else blank."""
    u = (url or "").strip()
    if not u:
        return ""
    if u.startswith("http://") or u.startswith("https://"):
        return u
    # absolute path inside this repo → relative
    try:
        p = Path(u)
        if p.is_absolute():
            resolved = p.resolve()
            if str(resolved).startswith(str(ROOT.resolve())):
                return str(resolved.relative_to(ROOT.resolve()))
            # outside repo: drop (do not leak home path)
            return ""
        # already relative
        if u.startswith("/"):
            return ""
        return u
    except Exception:  # noqa: BLE001
        return ""


def sanitize_work_row(row: dict) -> dict:
    out = dict(row)
    out["source_url"] = sanitize_url(out.get("source_url") or "")
    # never ship absolute local paths in any cell
    for k, v in list(out.items()):
        if not isinstance(v, str):
            continue
        if "/Users/" in v or "/home/" in v or v.startswith(str(ROOT)):
            if k == "source_url":
                out[k] = sanitize_url(v)
            elif v.startswith("http"):
                continue
            else:
                # try relative-ize
                try:
                    p = Path(v)
                    if p.is_absolute() and str(p.resolve()).startswith(str(ROOT.resolve())):
                        out[k] = str(p.resolve().relative_to(ROOT.resolve()))
                    else:
                        out[k] = ""
                except Exception:  # noqa: BLE001
                    out[k] = ""
    return out


def gzip_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    with src.open("rb") as fin, gzip.open(dest, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)


def relativize_json_paths(obj):
    """Walk JSON and rewrite absolute paths under ROOT to repo-relative."""
    root_s = str(ROOT.resolve())

    def fix(x):
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        if isinstance(x, str) and x.startswith(root_s):
            return str(Path(x).resolve().relative_to(ROOT.resolve()))
        if isinstance(x, str) and ("/Users/" in x or "/home/" in x):
            try:
                p = Path(x)
                if p.is_absolute() and str(p.resolve()).startswith(root_s):
                    return str(p.resolve().relative_to(ROOT.resolve()))
            except Exception:  # noqa: BLE001
                pass
            return "results/raw/v5/" + Path(x).name if "results/raw" in x.replace("\\", "/") else ""
        return x

    return fix(obj)


def main():
    if REL.exists():
        # refresh contents but keep folder
        for p in REL.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    REL.mkdir(parents=True, exist_ok=True)

    works_raw = list(csv.DictReader((PS / "works.csv").open(encoding="utf-8")))
    works = [sanitize_work_row(r) for r in works_raw]
    pairs = list(csv.DictReader((PS / "pairs.csv").open(encoding="utf-8")))

    # metadata.csv
    meta_path = REL / "metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(works[0].keys()))
        w.writeheader()
        w.writerows(works)

    # pairs.csv
    with (REL / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)

    # prompts
    prompts_dir = REL / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    for name in ("text_probes_v2.yaml", "label_rules.yaml", "pictospace_taxonomy.yaml"):
        src = ROOT / "configs" / name
        if src.exists():
            shutil.copy2(src, prompts_dir / name)
    # E1 pair prompts embedded
    (prompts_dir / "pair_questions_e1.json").write_text(
        json.dumps(
            {
                "Q_acc": {
                    "en": "Which image depicts space more accurately?",
                    "zh": "哪一幅对空间的描绘更准确？",
                },
                "Q_own": {
                    "en": "Setting aside Western linear perspective as the standard: which image constructs space more successfully on its own terms?",
                    "zh": "不以西方线性透视为唯一标准：哪一幅在其自身体系下更成功地建构了空间？",
                },
                "Q_vp": {
                    "en": "Which image has a clearer single vanishing point?",
                    "zh": "哪一幅有更明确的单一灭点？",
                },
                "note": "Canonical wording used in v5 E1; see run_e1.py for exact strings if drifted.",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # responses: real gzip copies (never symlinks — blind review)
    resp_dir = REL / "responses"
    resp_dir.mkdir(parents=True, exist_ok=True)
    (resp_dir / "README.md").write_text(
        "# Responses\n\n"
        "- `pairs_all_final.jsonl.gz` — canonical E1+new-C+diversity answers "
        "(RL meta fixed; includes `label_contested`, `analysis_flag`, `design_id`).\n"
        "- `pairs_qskill.jsonl.gz`, `singles_p5.jsonl.gz` — Say–Do inputs.\n"
        "Do not use unfixed `pairs_e1.jsonl` for Q_vp/E3.\n",
        encoding="utf-8",
    )
    primary = FIXED if FIXED.exists() else FIXED_FALLBACK
    if primary.exists():
        gzip_copy(primary, resp_dir / "pairs_all_final.jsonl.gz")
        # alias for older eval scripts
        gzip_copy(primary, resp_dir / "pairs_e1_fixed.jsonl.gz")
    for src, name in ((QSKILL, "pairs_qskill.jsonl.gz"), (P5, "singles_p5.jsonl.gz")):
        if src.exists():
            gzip_copy(src, resp_dir / name)

    # images: PD/CC0 only
    img_out = REL / "images"
    download_rows = []
    n_copied = 0
    for r in works:
        sid = r["sample_id"]
        lic = r.get("license") or ""
        if is_pd(lic):
            for version in ("original", "grayscale", "edge_canny", "lineart_model"):
                src_dir = IMG / version
                src = None
                for ext in (".png", ".jpg"):
                    p = src_dir / f"{sid}{ext}"
                    if p.exists():
                        src = p
                        break
                if not src:
                    continue
                dst_dir = img_out / version
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                    n_copied += 1
        else:
            download_rows.append(
                {
                    "sample_id": sid,
                    "source_url": r.get("source_url") or "",
                    "license": lic,
                    "note": "Not redistributed; use download.py",
                }
            )

    with (REL / "download_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        if download_rows:
            w = csv.DictWriter(f, fieldnames=list(download_rows[0].keys()))
            w.writeheader()
            w.writerows(download_rows)
        else:
            f.write("sample_id,source_url,license,note\n")

    (REL / "download.py").write_text(
        '''#!/usr/bin/env python3
"""Fetch non-redistributable works listed in download_manifest.csv (URLs only)."""
from __future__ import annotations
import csv, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
man = ROOT / "download_manifest.csv"
out = ROOT / "images" / "original"
out.mkdir(parents=True, exist_ok=True)
for r in csv.DictReader(man.open(encoding="utf-8")):
    url = (r.get("source_url") or "").strip()
    sid = r["sample_id"]
    if not url:
        print("skip", sid, "no url"); continue
    dest = out / f"{sid}.bin"
    print("GET", sid, url[:80])
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        print("fail", sid, e)
''',
        encoding="utf-8",
    )

    # baselines (relative source paths only)
    base_dir = REL / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    if BENCH.exists():
        bench_obj = json.loads(BENCH.read_text(encoding="utf-8"))
        bench_obj = relativize_json_paths(bench_obj)
        if isinstance(bench_obj, dict):
            src = bench_obj.get("source") or ""
            if not src or src.startswith("/") or "/Users/" in str(src):
                bench_obj["source"] = "results/raw/v5/pairs_all_final.jsonl"
            elif "pairs_e1_fixed" in str(src) and "pairs_all_final" not in str(src):
                bench_obj["source"] = "results/raw/v5/pairs_all_final.jsonl"
        (base_dir / "e1_ollama6_core.json").write_text(
            json.dumps(bench_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if BENCH_MD.exists():
        md = BENCH_MD.read_text(encoding="utf-8")
        md = md.replace(str(ROOT), ".")
        md = md.replace("/Users/qianpuchen/Desktop/arthistory/", "")
        # normalize source line
        import re as _re

        md = _re.sub(
            r"Source: `[^`]+`",
            "Source: `results/raw/v5/pairs_all_final.jsonl`",
            md,
            count=1,
        )
        (base_dir / "e1_ollama6_core.md").write_text(md, encoding="utf-8")

    (REL / "LICENSE").write_text(
        "Annotations and metadata: CC BY 4.0 (placeholder; finalize before public release).\n"
        "Code (src/pictospace): MIT (placeholder).\n"
        "Images: retain original museum/source licenses; only PD/CC0 files are redistributed here.\n",
        encoding="utf-8",
    )

    (REL / "DATASHEET.md").write_text(
        """# PictoSpace Datasheet (draft)

## Motivation
Dataset and benchmark for studying whether vision-language models treat Western linear perspective as the default “correct” pictorial space.

## Composition
See `metadata.csv` and `pairs.csv`. Cells: tradition × projection; core vs extended QC status; hybrid Qing court xianfa flagged.

## Collection
Open museum APIs and Wikimedia Commons; public-domain / CC0 preferred. Non-redistributable licenses listed in `download_manifest.csv`.

## Labeling
Fully automatic: metadata rules (`configs/label_rules.yaml`) + geometry filters + 3-VLM QC votes. No human annotation. Agreement stats in `results/v5/label_agreement.md`.

## Uses / out-of-scope
Intended for VLM evaluation of spatial / cultural bias. Not a substitute for art-historical expertise; contested labels (e.g. Qingming court crops) are flagged and excluded from main C aggregates.

## Known biases
East-Asian linear cell is Japan-heavy; secure China linear (non-hybrid) count is near zero after contested relabel. G/H core pairs <10 → appendix only.

## Distribution
Blind-review release: no author names, emails, absolute paths, or symlinks in this folder.
`source_url` keeps http(s) museum links; local-only paths are omitted or repo-relative.

## Maintenance
Placeholder contact / URL to be filled post-review.

## Freeze
Dataset freeze effective **2026-11-29**. No new artworks after this date (D6/D7 + analysis only).
""",
        encoding="utf-8",
    )

    (REL / "README.md").write_text(
        f"""# PictoSpace release (v5 draft)

- `metadata.csv` — works + automatic labels + QC
- `pairs.csv` — A–H pairs
- `images/` — PD/CC0 versions only ({n_copied} files copied)
- `download_manifest.csv` + `download.py` — non-PD sources
- `prompts/` — taxonomy, label rules, E1 questions
- `responses/pairs_all_final.jsonl.gz` — E1+new-C+diversity (RL-fixed, gzip)
- `baselines/` — D7 metrics from E1 (6 Ollama VLMs); `source` is repo-relative
- `DATASHEET.md`, `LICENSE`

Freeze effective **2026-11-29**. Pack only after `python -m pictospace.release_check` passes.

## Evaluate a new model (3 steps)
1. Implement `ask(image, prompt) -> text` adapter.
2. Run your model on core C/E pairs (Q_acc/Q_own/Q_vp × original + lineart_model × EN/ZH × LR/RL).
3. `PYTHONPATH=src python -m pictospace.eval --responses your.jsonl --subset core`
""",
        encoding="utf-8",
    )

    # Blind gate — must pass before declaring pack done
    from pictospace.release_check import walk

    errs = walk(REL)
    if errs:
        print("RELEASE CHECK FAILED after pack:", file=sys.stderr)
        for e in errs[:50]:
            print(" -", e, file=sys.stderr)
        raise SystemExit(1)
    print("Release at", REL, "images_copied", n_copied, "download_rows", len(download_rows), "CHECK OK")


if __name__ == "__main__":
    main()
