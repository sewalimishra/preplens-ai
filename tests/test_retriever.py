import hashlib
import math
import re

import pytest

chromadb = pytest.importorskip("chromadb")

from preplens.retriever import ChromaRetriever, ChunkRecord  # noqa: E402
from preplens.schemas import Mode  # noqa: E402


class HashEmbedding(chromadb.EmbeddingFunction):
    """Offline stand-in for a real embedding model: hashed bag-of-words, unit length."""

    DIM = 128

    def __init__(self):
        pass

    def __call__(self, input):
        vectors = []
        for text in input:
            vec = [0.0] * self.DIM
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name():
        return "preplens-test-hash"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding()


def meta(upsc=True, uppcs=True, source="Test source", subject="Polity"):
    return {"source": source, "subject": subject, "exam_upsc": upsc, "exam_uppcs": uppcs}


@pytest.fixture
def retriever(tmp_path):
    r = ChromaRetriever(str(tmp_path / "db"), top_k=3, min_score=0.2, embedding_function=HashEmbedding())
    r.add(
        [
            ChunkRecord("polity-0000", "Article 32 gives the right to constitutional remedies and writs such as habeas corpus", meta(uppcs=False)),
            ChunkRecord("history-0000", "The Indus Valley Civilization had planned cities such as Harappa and Mohenjo-daro", meta(subject="History")),
        ]
    )
    return r


def test_relevant_chunk_is_returned_with_label_and_metadata(retriever):
    results = retriever.retrieve("Article 32 writs habeas corpus", Mode.UPSC_PRELIMS)
    assert results[0].chunk_id == "polity-0000"
    assert results[0].label == "S1"
    assert results[0].subject == "Polity" and results[0].source == "Test source"
    assert results[0].score >= 0.2


def test_irrelevant_chunks_fall_below_the_threshold(retriever):
    results = retriever.retrieve("Article 32 writs habeas corpus", Mode.UPSC_PRELIMS)
    assert all(r.chunk_id != "history-0000" for r in results)


def test_unrelated_topic_returns_nothing(retriever):
    assert retriever.retrieve("monetary policy repo rate inflation", Mode.UPSC_PRELIMS) == []


def test_exam_mode_filters_chunks(retriever):
    # the polity chunk is tagged UPSC only, so UPPCS mode must not see it
    results = retriever.retrieve("Article 32 writs habeas corpus", Mode.UPPCS)
    assert all(r.chunk_id != "polity-0000" for r in results)
    history = retriever.retrieve("Indus Valley planned cities Harappa", Mode.UPPCS)
    assert history and history[0].chunk_id == "history-0000"


def test_upsert_does_not_duplicate_and_reset_empties(retriever):
    before = retriever.count()
    retriever.add([ChunkRecord("polity-0000", "Article 32 updated text about writs", meta())])
    assert retriever.count() == before
    retriever.reset()
    assert retriever.count() == 0
    assert retriever.retrieve("Article 32", Mode.UPSC_PRELIMS) == []
