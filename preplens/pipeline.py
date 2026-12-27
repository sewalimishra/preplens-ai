"""The PrepLens pipeline: retrieve -> grounded brief -> tricks/traps/MCQs -> citation check.

Design choices worth knowing about:
* Two chained LLM calls instead of one giant prompt. The second call reads the finished
  brief plus the same source excerpts, so traps are built on verified facts.
* The model must cite excerpt labels (S1, S2 ...). Code then checks every label against what
  was actually retrieved and drops anything uncited or mis-cited. The model is never trusted
  to police itself.
* If nothing relevant is retrieved, the pipeline answers "not covered" without calling the LLM.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

from preplens.config import Settings, get_settings
from preplens.llm import LLMClient
from preplens.prompts import load_prompts
from preplens.retriever import Retriever, RetrievedChunk
from preplens.schemas import (
    MCQ,
    BriefContent,
    BriefRequest,
    BriefResponse,
    Diagnostics,
    Fact,
    SourceRef,
    TrapItem,
    TrapsContent,
)

MAX_ATTEMPTS = 2  # one initial try plus one retry when the JSON is invalid

T = TypeVar("T", bound=BaseModel)


class GenerationError(RuntimeError):
    """The model could not produce valid JSON, even after a retry."""


def parse_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences and chatter)."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object found in the model reply")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model reply was JSON but not an object")
    return parsed


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{c.label}] (source: {c.source} | subject: {c.subject})\n{c.text}" for c in chunks
    )


@dataclass
class _Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    json_retries: int = 0
    citations_checked: int = 0
    citations_dropped: int = 0
    items_dropped: int = 0
    traps_failed: bool = False


class PrepLensPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings | None = None):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()
        self.prompts = load_prompts(self.settings.prompt_version)

    # ------------------------------------------------------------------ public

    def generate(self, request: BriefRequest) -> BriefResponse:
        usage = _Usage()
        chunks = self.retriever.retrieve(request.topic, request.mode)
        sources = [
            SourceRef(
                label=c.label,
                chunk_id=c.chunk_id,
                source=c.source,
                subject=c.subject,
                score=c.score,
                preview=c.text[:200],
            )
            for c in chunks
        ]
        if not chunks:
            return self._not_covered(
                request,
                sources,
                usage,
                "The knowledge base has no material close enough to this topic. "
                "Try a broader topic, or add sources that cover it.",
            )

        context = format_context(chunks)
        valid_labels = {c.label for c in chunks}
        guidance = self.prompts.modes[request.mode.value]
        header = f"TOPIC: {request.topic}\nMODE: {request.mode.value}\nMODE GUIDANCE: {guidance}\n\n"

        # Stage 1: grounded brief
        brief_user = f"{header}CONTEXT:\n{context}\n\nWrite the brief now as one JSON object."
        brief = self._call_json(self.prompts.brief_system, brief_user, BriefContent, usage)
        brief = self._ground_brief(brief, valid_labels, usage)
        if not brief.core_facts:
            return self._not_covered(
                request,
                sources,
                usage,
                "The retrieved material did not contain citable facts for this topic.",
            )

        # Stage 2: tricks, traps and MCQs, built on the verified brief
        traps_user = (
            f"{header}BRIEF (already written):\n{brief.model_dump_json(indent=2)}\n\n"
            f"CONTEXT:\n{context}\n\n"
            "Write the tricks, traps and MCQs now as one JSON object."
        )
        traps: TrapsContent | None = None
        message: str | None = None
        try:
            traps = self._call_json(self.prompts.traps_system, traps_user, TrapsContent, usage)
            traps = self._ground_traps(traps, valid_labels, usage)
        except GenerationError:
            usage.traps_failed = True
            message = "The brief was generated, but trap analysis could not be produced this time."

        return BriefResponse(
            topic=request.topic,
            mode=request.mode,
            status="ok",
            message=message,
            brief=brief,
            traps=traps,
            sources=sources,
            diagnostics=self._diagnostics(usage),
        )

    # ----------------------------------------------------------------- helpers

    def _call_json(self, system: str, user: str, model_cls: type[T], usage: _Usage) -> T:
        prompt = user
        last_error: Exception | None = None
        for _ in range(MAX_ATTEMPTS):
            result = self.llm.complete(system, prompt)
            usage.input_tokens += result.input_tokens
            usage.output_tokens += result.output_tokens
            try:
                return model_cls.model_validate(parse_json_object(result.text))
            except ValueError as exc:  # JSONDecodeError and pydantic ValidationError both subclass it
                last_error = exc
                usage.json_retries += 1
                reason = str(exc).splitlines()[0][:200]
                prompt = (
                    f"{user}\n\nYour previous reply was not usable ({reason}). "
                    "Reply again with ONLY the JSON object, matching the schema exactly."
                )
        raise GenerationError(f"Model did not return valid JSON: {last_error}")

    def _clean_ids(self, ids: list[str], valid: set[str], usage: _Usage) -> list[str]:
        unique = list(dict.fromkeys(ids))
        kept = [i for i in unique if i in valid]
        usage.citations_checked += len(unique)
        usage.citations_dropped += len(unique) - len(kept)
        return kept

    def _ground_brief(self, brief: BriefContent, valid: set[str], usage: _Usage) -> BriefContent:
        facts: list[Fact] = []
        for fact in brief.core_facts:
            ids = self._clean_ids(fact.source_ids, valid, usage)
            if ids:
                facts.append(Fact(statement=fact.statement, source_ids=ids))
            else:
                usage.items_dropped += 1
        explanation = brief.concept_explanation
        explanation_ids = self._clean_ids(brief.explanation_source_ids, valid, usage)
        if explanation and not explanation_ids:
            explanation = ""  # an uncited explanation is not shown
            usage.items_dropped += 1
        return BriefContent(
            core_facts=facts,
            concept_explanation=explanation,
            explanation_source_ids=explanation_ids,
            exam_relevance=brief.exam_relevance,
        )

    def _ground_traps(self, traps: TrapsContent, valid: set[str], usage: _Usage) -> TrapsContent:
        kept_traps: list[TrapItem] = []
        for item in traps.traps:
            ids = self._clean_ids(item.source_ids, valid, usage)
            if ids:
                kept_traps.append(item.model_copy(update={"source_ids": ids}))
            else:
                usage.items_dropped += 1
        kept_mcqs: list[MCQ] = []
        for mcq in traps.mcqs:
            ids = self._clean_ids(mcq.source_ids, valid, usage)
            if ids:
                kept_mcqs.append(mcq.model_copy(update={"source_ids": ids}))
            else:
                usage.items_dropped += 1
        return TrapsContent(tricks=traps.tricks, traps=kept_traps, mcqs=kept_mcqs)

    def _diagnostics(self, usage: _Usage) -> Diagnostics:
        s = self.settings
        cost = None
        if s.price_in_per_mtok is not None and s.price_out_per_mtok is not None:
            cost = round(
                (usage.input_tokens * s.price_in_per_mtok + usage.output_tokens * s.price_out_per_mtok)
                / 1_000_000,
                6,
            )
        return Diagnostics(
            model=s.model,
            prompt_version=self.prompts.version,
            json_retries=usage.json_retries,
            citations_checked=usage.citations_checked,
            citations_dropped=usage.citations_dropped,
            items_dropped=usage.items_dropped,
            traps_failed=usage.traps_failed,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            estimated_cost_usd=cost,
        )

    def _not_covered(
        self, request: BriefRequest, sources: list[SourceRef], usage: _Usage, message: str
    ) -> BriefResponse:
        return BriefResponse(
            topic=request.topic,
            mode=request.mode,
            status="not_covered",
            message=message,
            sources=sources,
            diagnostics=self._diagnostics(usage),
        )
