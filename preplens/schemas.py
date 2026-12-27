"""Pydantic models: the API contract and the JSON shapes the LLM must produce."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Mode(str, Enum):
    UPSC_PRELIMS = "UPSC_PRELIMS"
    UPSC_MAINS = "UPSC_MAINS"
    UPPCS = "UPPCS"

    @property
    def exam_key(self) -> str:
        """Which exam tag to filter the knowledge base on."""
        return "uppcs" if self is Mode.UPPCS else "upsc"


class BriefRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    mode: Mode = Mode.UPSC_PRELIMS

    @field_validator("topic")
    @classmethod
    def _strip_topic(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 2:
            raise ValueError("topic must contain at least 2 characters")
        return value


# ---- What the LLM must return (stage 1: the brief) -------------------------


class Fact(BaseModel):
    statement: str
    source_ids: list[str] = Field(default_factory=list)


class BriefContent(BaseModel):
    core_facts: list[Fact] = Field(default_factory=list)
    concept_explanation: str = ""
    explanation_source_ids: list[str] = Field(default_factory=list)
    exam_relevance: str = ""


# ---- What the LLM must return (stage 2: tricks, traps, MCQs) ----------------


class TrapItem(BaseModel):
    trap: str
    why_it_is_a_trap: str
    source_ids: list[str] = Field(default_factory=list)


class MCQ(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    answer_index: int = Field(ge=0, le=3)
    explanation: str
    trap_option_note: str = ""
    source_ids: list[str] = Field(default_factory=list)


class TrapsContent(BaseModel):
    tricks: list[str] = Field(default_factory=list)
    traps: list[TrapItem] = Field(default_factory=list)
    mcqs: list[MCQ] = Field(default_factory=list)


# ---- API response -----------------------------------------------------------


class SourceRef(BaseModel):
    label: str
    chunk_id: str
    source: str
    subject: str
    score: float
    preview: str


class Diagnostics(BaseModel):
    model: str = ""
    prompt_version: str = ""
    json_retries: int = 0
    citations_checked: int = 0
    citations_dropped: int = 0
    items_dropped: int = 0
    traps_failed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class BriefResponse(BaseModel):
    topic: str
    mode: Mode
    status: Literal["ok", "not_covered"]
    message: str | None = None
    brief: BriefContent | None = None
    traps: TrapsContent | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)
