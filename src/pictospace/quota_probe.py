#!/usr/bin/env python3
"""Probe Ollama Cloud quota / connectivity for mistral (and optionally other models).

Fixes: chat_text returns a plain str by default — use return_meta=True for status dict.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acl.model_ollama_cloud import OllamaCloud, load_dotenv  # noqa: E402


def probe(model: str) -> dict:
    load_dotenv()
    c = OllamaCloud(model=model)
    out = {
        "model": model,
        "host": c.host,
        "available_key": c.available(),
        "ok": False,
        "status": "",
        "reply": "",
        "error": "",
    }
    if not c.available():
        out["error"] = "OLLAMA_API_KEY not set"
        out["status"] = "no_key"
        return out
    try:
        meta = c.chat_text(
            "Reply with exactly: OK",
            temperature=0.0,
            max_tokens=32,
            return_meta=True,
        )
        # return_meta → dict {text,status,...}; without it → str
        if isinstance(meta, dict):
            text = (meta.get("text") or "").strip()
            status = meta.get("status") or ""
        else:
            text = (meta or "").strip()
            status = "ok" if text else "empty"
        out["reply"] = text[:120]
        out["status"] = status
        err_blob = text.lower()
        if "monthly usage limit" in err_blob or "usage limit" in err_blob:
            out["status"] = "quota"
            out["error"] = text[:200]
        elif status in ("ok", "ok_think_fallback") or "ok" in text.lower():
            out["ok"] = True
        else:
            out["error"] = text[:200] or status
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        out["error"] = msg[:300]
        out["status"] = "quota" if "usage limit" in msg.lower() else "error"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistral-large-4:cloud")
    args = ap.parse_args()
    r = probe(args.model)
    print(r)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
