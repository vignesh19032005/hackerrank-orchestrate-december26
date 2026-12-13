"""The only module that talks to a model. Answers are cached with their token counts."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from config import Settings

log = logging.getLogger(__name__)

Message = dict[str, Any]


class ModelError(RuntimeError):
    """The model could not give a usable answer after every retry."""


@dataclass
class Reply:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


MAX_IMAGE_SIDE = 1024
TEXT_IMAGE_SIDE = 1800


def image_payload(path: Path, enlarge: bool = False) -> str:
    """Re-encode as PNG: the server rejects some valid JPEG files."""
    buffer = io.BytesIO()
    with Image.open(path) as source:
        picture = source.convert("RGB")
        if enlarge:
            # Small print is misread at delivered size, so it is enlarged before reading.
            scale = min(3.0, TEXT_IMAGE_SIDE / max(picture.size))
            size = (round(picture.width * scale), round(picture.height * scale))
            picture = picture.resize(size, Image.Resampling.LANCZOS)
        else:
            picture.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        picture.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class OllamaClient:
    """Chat client for a local Ollama server."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.settings = settings
        self.model = model or settings.agent_model
        self.cache_dir = settings.cache_dir / "llm"
        self.usage = Usage()

    def chat(
        self,
        messages: list[Message],
        schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
    ) -> Reply:
        """One model turn. `schema` constrains the reply to JSON."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {
                "temperature": self.settings.temperature,
                "seed": self.settings.seed,
                "num_ctx": self.settings.context_tokens,
                "num_predict": max_tokens,
            },
        }
        if schema:
            payload["format"] = schema
        if tools:
            payload["tools"] = tools
        cached = self._read_cache(payload)
        reply = cached or self._send(payload)
        if cached is None:
            self._write_cache(payload, reply)
        self.usage.calls += 1
        self.usage.input_tokens += reply.input_tokens
        self.usage.output_tokens += reply.output_tokens
        self.usage.seconds += reply.seconds
        return reply

    def structured(
        self, messages: list[Message], schema: dict[str, Any], max_tokens: int = 1024
    ) -> dict[str, Any]:
        """Return parsed JSON, asking the model to repair it once if needed."""
        history = list(messages)
        for _ in range(self.settings.max_retries):
            reply = self.chat(history, schema=schema, max_tokens=max_tokens)
            try:
                parsed = json.loads(reply.content)
                if isinstance(parsed, dict):
                    return parsed
                problem = "the reply was not a JSON object"
            except json.JSONDecodeError as error:
                problem = str(error)
            history += [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": f"That was not valid JSON ({problem}). Reply again."},
            ]
        raise ModelError(f"{self.model} did not return valid JSON")

    def _send(self, payload: dict[str, Any]) -> Reply:
        request = urllib.request.Request(
            f"{self.settings.ollama_host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        last: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            started = time.monotonic()
            try:
                with urllib.request.urlopen(
                    request, timeout=self.settings.request_timeout_s
                ) as response:
                    body = json.load(response)
                message = body.get("message", {})
                return Reply(
                    content=message.get("content", ""),
                    tool_calls=message.get("tool_calls") or [],
                    input_tokens=body.get("prompt_eval_count", 0),
                    output_tokens=body.get("eval_count", 0),
                    seconds=round(time.monotonic() - started, 2),
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                last = error
                log.warning("model call failed (attempt %s): %s", attempt + 1, error)
                time.sleep(2**attempt)
        raise ModelError(f"cannot reach {self.model}: {last}")

    def _cache_path(self, payload: dict[str, Any]) -> Path:
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, payload: dict[str, Any]) -> Reply | None:
        path = self._cache_path(payload)
        if not self.settings.use_cache or not path.exists():
            return None
        return Reply(**json.loads(path.read_text(encoding="utf-8")))

    def _write_cache(self, payload: dict[str, Any], reply: Reply) -> None:
        if not self.settings.use_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path(payload).write_text(json.dumps(reply.__dict__), encoding="utf-8")
