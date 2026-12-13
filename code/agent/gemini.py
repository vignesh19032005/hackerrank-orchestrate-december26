"""Optional hosted models through OpenAI-compatible endpoints.

Same interface as the local client, so the agent code does not change. Used only when
the model name starts with "gemini", "nim:" (NVIDIA) or "zai:" (Z.ai).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from agent.llm import Message, ModelError, OllamaClient, Reply
from config import Settings

log = logging.getLogger(__name__)

# name prefix -> (endpoint, environment variable holding the key)
PROVIDERS = {
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
    ),
    "nim:": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
    "zai:": ("https://api.z.ai/api/paas/v4/chat/completions", "ZAI_API_KEY"),
}
_WRAPPING = re.compile(r"<think>.*?</think>|^\s*```(?:json)?|```\s*$", re.S)
THINKING_ALLOWANCE = 3000
MAX_ATTEMPTS = 12
MAX_WAIT_S = 90
TIMEOUT_S = 120
GIVE_UP_AFTER = 3  # calls in a row that used every attempt


def make_client(settings: Settings, model: str | None = None) -> OllamaClient:
    name = model or settings.agent_model
    client = HostedClient if name.startswith(tuple(PROVIDERS)) else OllamaClient
    return client(settings, name)


def _wait_seconds(detail: str, attempt: int) -> int:
    """At least what the server asks for, growing with each attempt, never above the cap."""
    asked = re.search(r'"retryDelay":\s*"(\d+)', detail)
    server = int(asked.group(1)) + 1 if asked else 0
    return min(max(server, 10 * attempt), MAX_WAIT_S)


def _to_openai(messages: list[Message]) -> list[Message]:
    """Translate local-style images and tool turns. Tool results follow their calls in order."""
    out: list[Message] = []
    waiting: list[str] = []
    for message in messages:
        if message.get("images"):
            parts: list[dict[str, Any]] = [{"type": "text", "text": message["content"]}]
            parts += [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}
                for image in message["images"]
            ]
            out.append({"role": message["role"], "content": parts})
        elif message.get("tool_calls"):
            calls = [_call_to_openai(call) for call in message["tool_calls"]]
            waiting = [call["id"] for call in calls]
            out.append({"role": "assistant", "content": message["content"], "tool_calls": calls})
        elif message["role"] == "tool":
            call_id = waiting.pop(0)
            out.append({"role": "tool", "tool_call_id": call_id, "content": message["content"]})
        else:
            out.append(message)
    return out


def _call_to_openai(call: dict[str, Any]) -> dict[str, Any]:
    function = call["function"]
    arguments = json.dumps(function.get("arguments") or {})
    return {**call, "type": "function", "function": {**function, "arguments": arguments}}


def _call_from_openai(call: dict[str, Any]) -> dict[str, Any]:
    """Keep every field, including the thought signature that must be sent back."""
    function = call["function"]
    arguments = json.loads(function.get("arguments") or "{}")
    return {**call, "function": {**function, "arguments": arguments}}


class HostedClient(OllamaClient):
    """Hosted model with the same caching and token accounting as the local one."""

    exhausted = ""
    failed_in_a_row = 0

    def _send(self, payload: dict[str, Any]) -> Reply:
        body: dict[str, Any] = {
            "model": payload["model"].split(":", 1)[-1],
            "messages": _to_openai(payload["messages"]),
            "temperature": self.settings.temperature,
            "max_tokens": payload["options"]["num_predict"] + THINKING_ALLOWANCE,
        }
        if payload["model"].startswith("gemini"):
            body["reasoning_effort"] = os.environ.get("CAMPAIGN_REASONING_EFFORT", "low")
        elif payload["model"].startswith("nim:nvidia/"):
            # Otherwise the whole allowance can go on hidden thinking and the reply is empty.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if "format" in payload:
            schema = {"name": "answer", "schema": payload["format"]}
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        if "tools" in payload:
            body["tools"] = payload["tools"]
        started = time.monotonic()
        data = self._post(json.dumps(body).encode("utf-8"))
        message = data["choices"][0].get("message", {})
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        return Reply(
            content=_WRAPPING.sub("", message.get("content") or "").strip(),
            tool_calls=[_call_from_openai(c) for c in message.get("tool_calls") or []],
            input_tokens=prompt_tokens,
            output_tokens=usage.get("total_tokens", 0) - prompt_tokens,
            seconds=round(time.monotonic() - started, 2),
        )

    def _post(self, body: bytes) -> dict[str, Any]:
        if self.exhausted:
            raise ModelError(self.exhausted)
        url, key_name = next(v for k, v in PROVIDERS.items() if self.model.startswith(k))
        key = os.environ.get(key_name)
        if not key:
            raise ModelError(f"{key_name} is not set")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        request = urllib.request.Request(url, data=body, headers=headers)
        problem = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            detail = ""
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                    reply = json.load(response)
                self.failed_in_a_row = 0
                return reply
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="ignore")
                problem = f"HTTP {error.code}: {detail[:200]}"
                if error.code == 429 and "PerDay" in detail:
                    self.exhausted = f"daily free quota of {self.model} is used up"
                    break
                if error.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                problem = str(error)
            if attempt < MAX_ATTEMPTS:
                wait = _wait_seconds(detail, attempt)
                log.warning("%s busy (attempt %s), waiting %ss", self.model, attempt, wait)
                time.sleep(wait)
        else:
            self.failed_in_a_row += 1
            if self.failed_in_a_row >= GIVE_UP_AFTER:
                self.exhausted = f"{self.model} stayed unavailable for {GIVE_UP_AFTER} calls"
        raise ModelError(self.exhausted or f"{self.model} failed: {problem}")
