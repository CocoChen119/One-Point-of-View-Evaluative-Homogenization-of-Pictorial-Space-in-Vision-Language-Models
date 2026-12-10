#!/usr/bin/env python3
"""Blind-release gate: fail if release/ leaks absolute paths, usernames, emails, or symlinks.

Usage:
  PYTHONPATH=src python -m pictospace.release_check
  PYTHONPATH=src python -m pictospace.release_check --root data/pictospace/release
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REL = ROOT / "data" / "pictospace" / "release"

# Text-ish files to scan (skip binary images)
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".py",
    ".html",
    ".xml",
    ".tsv",
}
SKIP_DIR_NAMES = {"images"}  # binary; still check for symlinks via walk

ABS_PATH_RE = re.compile(
    r"(?:/Users/[^\s\"',]+|/home/[^\s\"',]+|"
    r"[A-Za-z]:\\(?:Users|Users\\)[^\s\"']+|"
    r"/var/folders/[^\s\"']+)",
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# known local username from this machine / generic home path user segment
USERNAME_RE = re.compile(r"(?:/Users/|/home/)([A-Za-z0-9._\-]+)")


def is_text(path: Path) -> bool:
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    # gzipped jsonl still text after decompress — check name
    name = path.name.lower()
    return name.endswith((".jsonl.gz", ".json.gz", ".csv.gz", ".md.gz"))


def scan_text(path: Path, rel_root: Path) -> list[str]:
    errs: list[str] = []
    try:
        if path.suffix.lower() == ".gz" or path.name.endswith(".gz"):
            import gzip

            raw = gzip.open(path, "rt", encoding="utf-8", errors="replace").read()
        else:
            raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        return [f"{path.relative_to(rel_root)}: unreadable ({e})"]

    for m in ABS_PATH_RE.finditer(raw):
        errs.append(f"{path.relative_to(rel_root)}: absolute path leak: {m.group(0)[:120]}")
    for m in EMAIL_RE.finditer(raw):
        # allow example.com placeholders
        addr = m.group(0)
        if addr.endswith(("@example.com", "@example.org", "@localhost")):
            continue
        errs.append(f"{path.relative_to(rel_root)}: email leak: {addr}")
    for m in USERNAME_RE.finditer(raw):
        errs.append(f"{path.relative_to(rel_root)}: username in path: {m.group(0)}")
    # bare /Users/ without full match already covered; also catch username alone in source fields
    if "qianpuchen" in raw.lower():
        errs.append(f"{path.relative_to(rel_root)}: local username string")
    return errs


def walk(rel: Path) -> list[str]:
    errs: list[str] = []
    if not rel.exists():
        return [f"release root missing: {rel}"]
    for p in sorted(rel.rglob("*")):
        if p.is_symlink():
            errs.append(f"{p.relative_to(rel)}: symlink → {p.readlink()}")
            continue
        if not p.is_file():
            continue
        # skip image binaries under images/
        try:
            rel_parts = p.relative_to(rel).parts
        except ValueError:
            continue
        if rel_parts and rel_parts[0] in SKIP_DIR_NAMES and p.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".gif",
            ".bin",
            ".tif",
            ".tiff",
        }:
            continue
        if is_text(p):
            errs.extend(scan_text(p, rel))
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blind-release safety check")
    ap.add_argument("--root", type=Path, default=DEFAULT_REL)
    args = ap.parse_args(argv)
    rel = args.root if args.root.is_absolute() else ROOT / args.root
    errs = walk(rel)
    if errs:
        print(f"RELEASE CHECK FAILED ({len(errs)} issues):", file=sys.stderr)
        for e in errs[:200]:
            print(" -", e, file=sys.stderr)
        if len(errs) > 200:
            print(f" ... and {len(errs) - 200} more", file=sys.stderr)
        return 1
    print(f"RELEASE CHECK OK: {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
