"""Loads a versioned prompt set from preplens/prompts/<version>/."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass(frozen=True)
class Prompts:
    version: str
    brief_system: str
    traps_system: str
    modes: dict[str, str]


def load_prompts(version: str) -> Prompts:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", version):
        raise ValueError(f"Invalid prompt version name: {version!r}")
    base = PROMPTS_DIR / version
    if not base.is_dir():
        raise FileNotFoundError(f"Prompt version '{version}' not found in {PROMPTS_DIR}")
    return Prompts(
        version=version,
        brief_system=(base / "brief_system.txt").read_text(encoding="utf-8").strip(),
        traps_system=(base / "traps_system.txt").read_text(encoding="utf-8").strip(),
        modes=json.loads((base / "modes.json").read_text(encoding="utf-8")),
    )
