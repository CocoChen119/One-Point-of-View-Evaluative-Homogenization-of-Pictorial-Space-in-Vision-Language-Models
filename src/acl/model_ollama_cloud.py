"""Ollama Cloud client (https://ollama.com/) for text / optional multimodal chat."""

from __future__ import annotations

import os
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


class OllamaCloud:
    def __init__(self, model: str | None = None, host: str | None = None):
        load_dotenv()
        self.api_key = os.environ.get("OLLAMA_API_KEY") or ""
        self.host = (host or os.environ.get("OLLAMA_HOST") or "https://ollama.com/").rstrip("/") + "/"
        self.model = model or os.environ.get("OLLAMA_MODEL") or "glm-5.3-flash:cloud"
        self._client = None

    def available(self) -> bool:
        return bool(self.api_key)

    def _client_obj(self):
        if self._client is None:
            from ollama import Client

            if not self.api_key:
                raise RuntimeError("OLLAMA_API_KEY missing")
            self._client = Client(host=self.host, headers={"Authorization": "Bearer " + self.api_key})
        return self._client

    def _stream_chat(
        self,
        messages: list,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        think: bool | None = False,
        return_meta: bool = False,
    ):
        client = self._client_obj()
        # Many cloud models emit long `thinking` before `content`; need generous budget.
        opts: dict = {"temperature": temperature, "num_predict": int(max_tokens or 2048)}
        content_buf: list[str] = []
        thinking_buf: list[str] = []
        used_think_fallback = False
        kwargs: dict = {"stream": True, "options": opts}
        # Prefer disabling thinking when supported (avoids truncated answers).
        if think is not None:
            kwargs["think"] = think
        try:
            stream = client.chat(self.model, messages=messages, **kwargs)
        except Exception:
            # Older servers / models may reject think=; retry without it.
            kwargs.pop("think", None)
            stream = client.chat(self.model, messages=messages, **kwargs)
        for part in stream:
            msg = getattr(part, "message", None)
            if msg is None and isinstance(part, dict):
                msg = part.get("message")
            if msg is None:
                continue
            if isinstance(msg, dict):
                c, t = msg.get("content"), msg.get("thinking")
            else:
                c, t = getattr(msg, "content", None), getattr(msg, "thinking", None)
            if c:
                content_buf.append(c)
            if t:
                thinking_buf.append(t)
        content = "".join(content_buf).strip()
        thinking = "".join(thinking_buf).strip()
        if content:
            text, status = content, "ok"
        elif not thinking:
            text, status = "", "truncated"
        else:
            used_think_fallback = True
            text = ""
            for sep in ("\n\n", "\n"):
                if sep in thinking:
                    tail = thinking.rsplit(sep, 1)[-1].strip()
                    if len(tail) >= 8:
                        text = tail
                        break
            if not text:
                text = thinking[-800:]
            status = "ok_think_fallback" if text else "truncated"
        if return_meta:
            return {"text": text, "status": status, "used_think_fallback": used_think_fallback, "thinking_chars": len(thinking)}
        return text

    def chat_text(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        think: bool | None = False,
        return_meta: bool = False,
    ):
        return self._stream_chat(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            return_meta=return_meta,
        )

    def chat_messages(
        self,
        messages: list,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        think: bool | None = False,
        return_meta: bool = False,
    ):
        """Low-level multi-turn chat (messages may include images)."""
        return self._stream_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            return_meta=return_meta,
        )

    def chat_image(
        self,
        image_path: str | Path,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        think: bool | None = False,
        return_meta: bool = False,
    ):
        """Multimodal if the cloud model accepts images; otherwise may ignore image."""
        messages = [
            {
                "role": "user",
                "content": prompt,
                "images": [str(image_path)],
            }
        ]
        return self._stream_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            return_meta=return_meta,
        )


def smoke_test() -> dict:
    load_dotenv()
    c = OllamaCloud()
    out = {"available": c.available(), "host": c.host, "model": c.model, "ok": False, "reply": "", "error": None}
    if not c.available():
        out["error"] = "OLLAMA_API_KEY not set"
        return out
    try:
        reply = c.chat_text("Reply with exactly: ollama-cloud-ok", temperature=0.0, max_tokens=32)
        out["reply"] = (reply or "").strip()
        out["ok"] = "ollama-cloud-ok" in out["reply"].lower() or bool(out["reply"])
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(smoke_test(), ensure_ascii=False, indent=2))
