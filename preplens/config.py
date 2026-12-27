"""Central settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _optional_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    model: str = "claude-sonnet-5-5"
    prompt_version: str = "v1"
    chroma_path: str = "./chroma_db"
    top_k: int = 6
    min_score: float = 0.30
    chunk_words: int = 220
    chunk_overlap: int = 40
    temperature: float | None = None
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None


def get_settings() -> Settings:
    """Read settings fresh each call so tests and scripts can change the environment."""
    return Settings(
        model=os.getenv("PREPLENS_MODEL", "claude-sonnet-5-5"),
        prompt_version=os.getenv("PREPLENS_PROMPT_VERSION", "v1"),
        chroma_path=os.getenv("PREPLENS_CHROMA_PATH", "./chroma_db"),
        top_k=int(os.getenv("PREPLENS_TOP_K", "6")),
        min_score=float(os.getenv("PREPLENS_MIN_SCORE", "0.30")),
        chunk_words=int(os.getenv("PREPLENS_CHUNK_WORDS", "220")),
        chunk_overlap=int(os.getenv("PREPLENS_CHUNK_OVERLAP", "40")),
        temperature=_optional_float("PREPLENS_TEMPERATURE"),
        price_in_per_mtok=_optional_float("PREPLENS_PRICE_IN_PER_MTOK"),
        price_out_per_mtok=_optional_float("PREPLENS_PRICE_OUT_PER_MTOK"),
    )
