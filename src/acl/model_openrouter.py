"""OpenRouter chat client (OpenAI-compatible, multimodal)."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_dotenv(path: Path | None = None) -> None:
    root = Path(__file__).resolve().parents[2]
    env_path = path or (root / ".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class OpenRouter:
    def __init__(self, model: str):
        load_dotenv()
        self.api_key = os.environ.get("OPENROUTER_API_KEY") or ""
        self.model = model
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.site_url = os.environ.get("OPENROUTER_SITE_URL") or "https://github.com/pictospace"
        self.site_title = os.environ.get("OPENROUTER_SITE_TITLE") or "PictoSpace"

    def available(self) -> bool:
        return bool(self.api_key)

    def _mime(self, path: Path) -> str:
        suf = path.suffix.lower()
        if suf in (".jpg", ".jpeg"):
            return "image/jpeg"
        if suf == ".webp":
            return "image/webp"
        return "image/png"

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.site_title,
        }

    def _post(self, body: dict) -> dict:
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url, data=raw, headers=self._headers())
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _shapes(self, temperature: float, think: bool | None) -> list[dict]:
        shapes: list[dict] = []
        if think is False:
            for effort in ("none", "minimal", "low"):
                shapes.append(
                    {
                        "temperature": float(temperature),
                        "reasoning": {"effort": effort, "exclude": True},
                    }
                )
            shapes.append({"temperature": float(temperature)})
            for effort in ("none", "minimal", "low"):
                shapes.append({"reasoning": {"effort": effort, "exclude": True}})
            shapes.append({})
        else:
            shapes.append({"temperature": float(temperature)})
        return shapes

    @staticmethod
    def _params_of(body: dict) -> dict:
        return {
            "model": body.get("model"),
            "temperature": body.get("temperature"),
            "max_tokens": body.get("max_tokens"),
            "reasoning": body.get("reasoning"),
        }

    @staticmethod
    def _extract_text(data: dict) -> str:
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = msg.get("content")
        if isinstance(content, list):
            return "".join((p.get("text") or "") for p in content if isinstance(p, dict)).strip()
        return (content or "").strip()

    def chat_messages(
        self,
        messages: list,
        temperature: float = 0.0,
        max_tokens: int | None = 1024,
        think: bool | None = False,
        return_meta: bool = False,
        max_retries: int = 6,
    ):
        """Multi-turn chat; messages use OpenAI content parts (text / image_url)."""
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY missing")
        shapes = self._shapes(temperature, think)
        base = {
            "model": self.model,
            "max_tokens": int(max_tokens or 1024),
            "messages": messages,
        }
        last_err = None
        shape_idx = 0
        body = {**base, **shapes[shape_idx]}
        for attempt in range(max_retries + 1):
            try:
                data = self._post(body)
                text = self._extract_text(data)
                status = "ok" if text else "truncated"
                if return_meta:
                    return {
                        "text": text,
                        "status": status,
                        "usage": data.get("usage") or {},
                        "model": data.get("model") or self.model,
                        "request_params": self._params_of(body),
                    }
                return text
            except urllib.error.HTTPError as e:
                body_err = e.read().decode("utf-8", "replace")
                safe = body_err.replace(self.api_key, "***")[:500]
                last_err = f"HTTP {e.code}: {safe}"
                if e.code == 400 and shape_idx + 1 < len(shapes):
                    shape_idx += 1
                    body = {**base, **shapes[shape_idx]}
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    ra = e.headers.get("Retry-After") if e.headers else None
                    try:
                        delay = float(ra) if ra else min(3 * (2**attempt), 90)
                    except ValueError:
                        delay = min(3 * (2**attempt), 90)
                    time.sleep(delay)
                    continue
                if return_meta:
                    return {
                        "text": "",
                        "status": "error",
                        "error": last_err,
                        "usage": {},
                        "request_params": self._params_of(body),
                    }
                raise RuntimeError(last_err) from e
            except Exception as e:  # noqa: BLE001
                last_err = str(e)[:300]
                if attempt < max_retries and "timed out" not in last_err.lower():
                    time.sleep(min(3 * (2**attempt), 90))
                    continue
                if return_meta:
                    return {
                        "text": "",
                        "status": "error",
                        "error": last_err,
                        "usage": {},
                        "request_params": self._params_of(body),
                    }
                raise
        if return_meta:
            return {
                "text": "",
                "status": "error",
                "error": last_err or "unknown",
                "usage": {},
                "request_params": self._params_of(body),
            }
        raise RuntimeError(last_err or "unknown")

    def chat_image(
        self,
        image_path: str | Path,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = 1024,
        think: bool | None = False,
        return_meta: bool = False,
        max_retries: int = 6,
    ):
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY missing")
        path = Path(image_path)
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        data_url = f"data:{self._mime(path)};base64,{b64}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        return self.chat_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            return_meta=return_meta,
            max_retries=max_retries,
        )
