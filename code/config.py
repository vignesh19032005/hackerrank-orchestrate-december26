"""Single place for paths and settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


def _load_env_file() -> None:
    """Read KEY=value lines from a local .env file. Real environment variables win."""
    path = next((p for p in (CODE_DIR.parent / ".env", CODE_DIR / ".env") if p.is_file()), None)
    if path is None:
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, found, value = line.partition("=")
        if found and not name.strip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip())


_load_env_file()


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
    trace_dir: Path = Path(os.environ.get("CAMPAIGN_TRACE_DIR", CODE_DIR / "evaluation" / "traces"))
    cache_dir: Path = CODE_DIR / ".cache"
    use_cache: bool = os.environ.get("CAMPAIGN_NO_CACHE") != "1"
    ollama_host: str = os.environ.get("CAMPAIGN_OLLAMA_HOST", "http://[::1]:11434")
    agent_model: str = os.environ.get("CAMPAIGN_AGENT_MODEL", "gemma4:12b")
    writer_model: str = os.environ.get("CAMPAIGN_WRITER_MODEL") or os.environ.get(
        "CAMPAIGN_AGENT_MODEL", "gemma4:12b"
    )
    reviewer_model: str = os.environ.get("CAMPAIGN_REVIEWER_MODEL", "")
    seed: int = 7
    temperature: float = 0.0
    context_tokens: int = 16384
    request_timeout_s: float = 600.0
    max_retries: int = 2
    max_agent_steps: int = 8


SETTINGS = Settings()
