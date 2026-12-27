"""Test doubles: no network, no API key, no model download."""

from __future__ import annotations

import json

from preplens.llm import LLMResult
from preplens.retriever import RetrievedChunk
from preplens.schemas import Mode


class FakeLLM:
    """Returns queued replies in order and records every call."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: int = 3000) -> LLMResult:
        self.calls.append((system, user))
        if not self.replies:
            raise AssertionError("FakeLLM ran out of queued replies")
        return LLMResult(text=self.replies.pop(0), input_tokens=100, output_tokens=50)


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]):
        self.chunks = chunks

    def retrieve(self, topic: str, mode: Mode) -> list[RetrievedChunk]:
        return list(self.chunks)


def make_chunk(label: str = "S1", text: str = "Article 32 gives the right to move the Supreme Court.") -> RetrievedChunk:
    return RetrievedChunk(
        label=label, chunk_id=f"doc-{label}", text=text, source="Test source", subject="Polity", score=0.8
    )


GOOD_BRIEF = {
    "core_facts": [
        {"statement": "Article 32 gives the right to move the Supreme Court.", "source_ids": ["S1"]},
        {"statement": "Article 226 lets High Courts issue writs for any purpose.", "source_ids": ["S2"]},
    ],
    "concept_explanation": "The right to move the court makes the other rights enforceable.",
    "explanation_source_ids": ["S1"],
    "exam_relevance": "Frequent in UPSC Prelims.",
}

GOOD_TRAPS = {
    "tricks": ["Treat 'only' in an option as a warning sign."],
    "traps": [
        {
            "trap": "High Courts can issue writs only for Fundamental Rights.",
            "why_it_is_a_trap": "Article 226 allows writs for any other purpose as well.",
            "source_ids": ["S2"],
        }
    ],
    "mcqs": [
        {
            "question": "Which article gives the right to move the Supreme Court?",
            "options": ["Article 14", "Article 21", "Article 32", "Article 226"],
            "answer_index": 2,
            "explanation": "Article 32 is the right to constitutional remedies.",
            "trap_option_note": "Article 226 is tempting but it concerns High Courts.",
            "source_ids": ["S1"],
        }
    ],
}


def reply(payload: dict) -> str:
    return json.dumps(payload)
