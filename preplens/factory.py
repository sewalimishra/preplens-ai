"""Builds a ready-to-use pipeline from settings (shared by the API, the UI and the eval script)."""

from __future__ import annotations

from preplens.config import Settings, get_settings
from preplens.llm import AnthropicClient
from preplens.pipeline import PrepLensPipeline
from preplens.retriever import ChromaRetriever


def build_pipeline(settings: Settings | None = None) -> PrepLensPipeline:
    settings = settings or get_settings()
    retriever = ChromaRetriever(settings.chroma_path, settings.top_k, settings.min_score)
    llm = AnthropicClient(settings.model, settings.temperature)
    return PrepLensPipeline(retriever, llm, settings)
