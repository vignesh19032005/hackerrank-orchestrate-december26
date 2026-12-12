"""Look at the real image or video once, then judge placement requirements against it."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from agent.db import Row
from agent.interpret import prompt
from agent.llm import Message, ModelError, OllamaClient, image_payload

log = logging.getLogger(__name__)

MAX_FRAMES = 8
FRAME_WIDTH = 512
_VERDICT: dict[str, Any] = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "satisfies": {"type": "boolean"}},
    "required": ["reason", "satisfies"],
}


def video_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return float(result.stdout.strip())


def frame_times(duration: float) -> list[float]:
    """Always include the opening, then spread the rest across the clip."""
    count = min(MAX_FRAMES, max(2, int(duration) + 1))
    step = max(duration - 0.1, 0.0) / (count - 1)
    return [round(i * step, 1) for i in range(count)]


def extract_frame(video: Path, second: float, target: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(second),
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            f"scale={FRAME_WIDTH}:-2",
            "-y",
            str(target),
        ],
        check=True,
        timeout=120,
    )


def _timestamp(second: float) -> str:
    return f"{int(second) // 60:02d}:{int(second) % 60:02d}"


def _media_inputs(path: Path) -> tuple[list[str], str]:
    if path.suffix.lower() != ".mp4":
        return [image_payload(path)], "This is the still image of the ad."
    images: list[str] = []
    labels: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        for index, second in enumerate(frame_times(video_seconds(path))):
            frame = Path(folder) / f"frame_{index}.jpg"
            extract_frame(path, second, frame)
            if frame.exists():
                images.append(image_payload(frame))
                labels.append(_timestamp(second))
    return images, f"These are video frames in order, taken at {', '.join(labels)}."


class CreativeViewer:
    """Cached visual descriptions of ad assets."""

    def __init__(self, llm: OllamaClient, data_dir: Path) -> None:
        self.llm = llm
        self.data_dir = data_dir
        self._seen: dict[str, str] = {}

    def describe(self, ad: Row) -> str:
        """Visible content of an ad. Says so plainly when the media cannot be read."""
        media = ad["media_path"]
        if not media:
            return "Text-only ad: no image or video was delivered."
        if media not in self._seen:
            self._seen[media] = self._look(media)
        return self._seen[media]

    def _look(self, media: str) -> str:
        root = self.data_dir.resolve()
        files = [root / line.strip() for line in media.splitlines() if line.strip()]
        files = [f for f in files if f.is_file() and root in f.resolve().parents]
        if not files:
            return "Media file is not available, so its content is unknown."
        try:
            images: list[str] = []
            note = ""
            for file in files[:MAX_FRAMES]:
                batch, note = _media_inputs(file)
                images += batch
            if len(files) > 1:
                note = f"These are {len(images)} carousel images in their delivered order."
            reply = self.llm.chat(
                [
                    {"role": "system", "content": prompt("creative_view")},
                    {"role": "user", "content": note, "images": images},
                ],
                max_tokens=700,
            )
            return reply.content.strip()
        except (subprocess.SubprocessError, OSError, ValueError, ModelError) as error:
            log.warning("could not inspect %s: %s", media, error)
            return "Media could not be inspected."

    def matches(self, requirement: str, ads: list[Row]) -> dict[str, dict[str, Any]]:
        """For each ad: does the delivered creative satisfy the requirement, and why."""
        listing = "\n\n".join(
            f"ad_id: {ad['ad_id']}\ncopy: {ad['ad_copy']}\nbutton: {ad['cta']}\n"
            f"media: {self.describe(ad)}"
            for ad in ads
        )
        item = {
            "type": "object",
            "properties": {"ad_id": {"type": "string"}, **_VERDICT["properties"]},
            "required": ["ad_id", *_VERDICT["required"]],
        }
        schema = {
            "type": "object",
            "properties": {"ads": {"type": "array", "items": item}},
            "required": ["ads"],
        }
        messages = [
            {"role": "system", "content": prompt("creative_match")},
            {
                "role": "user",
                "content": f"Requirement: {requirement}\n\n<ads>\n{listing}\n</ads>",
            },
        ]
        raw = self.llm.structured(messages, schema, max_tokens=900)
        verdicts = {entry["ad_id"]: entry for entry in raw.get("ads", [])}
        return verdicts or self._one_verdict_each(messages, [ad["ad_id"] for ad in ads])

    def _one_verdict_each(
        self, messages: list[Message], ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Used when the model listed no ad: the schema now demands an answer per ad."""
        schema = {
            "type": "object",
            "properties": {i: _VERDICT for i in ids},
            "required": ids,
        }
        raw = self.llm.structured(messages, schema, max_tokens=900)
        if not all(isinstance(raw.get(i), dict) for i in ids):
            raise ModelError("no verdict for every ad")
        return {i: raw[i] for i in ids}
