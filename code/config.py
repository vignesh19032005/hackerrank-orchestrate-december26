"""Single place for paths and settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


def _default_data_dir() -> Path:
    """Find the kickoff dataset next to the code folder or inside it."""
    override = os.environ.get("CAMPAIGN_DATA_DIR")
    if override:
        return Path(override)
    for base in (CODE_DIR.parent, CODE_DIR, Path.cwd()):
        if (base / "dataset" / "marketing_requests.csv").exists():
            return base / "dataset"
    return CODE_DIR.parent / "dataset"


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Environment variables override the defaults."""

    data_dir: Path = _default_data_dir()
    output_path: Path = CODE_DIR.parent / "output.csv"
    trace_dir: Path = CODE_DIR / "evaluation" / "traces"
    cache_dir: Path = CODE_DIR / ".cache"
    use_cache: bool = os.environ.get("CAMPAIGN_NO_CACHE") != "1"
    ollama_host: str = os.environ.get("CAMPAIGN_OLLAMA_HOST", "http://[::1]:11434")
    agent_model: str = os.environ.get("CAMPAIGN_AGENT_MODEL", "gemma4:12b")
    seed: int = 7
    temperature: float = 0.0
    context_tokens: int = 16384
    request_timeout_s: float = 600.0
    max_retries: int = 2
    max_agent_steps: int = 8


SETTINGS = Settings()
