import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from preplens.api import app, get_pipeline  # noqa: E402
from preplens.config import Settings  # noqa: E402
from preplens.pipeline import PrepLensPipeline  # noqa: E402
from tests.fakes import GOOD_BRIEF, GOOD_TRAPS, FakeLLM, FakeRetriever, make_chunk, reply  # noqa: E402


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_pipeline(llm: FakeLLM, chunks=None):
    pipeline = PrepLensPipeline(
        FakeRetriever([make_chunk("S1"), make_chunk("S2")] if chunks is None else chunks), llm, Settings()
    )
    app.dependency_overrides[get_pipeline] = lambda: pipeline


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_modes(client):
    assert client.get("/modes").json() == ["UPSC_PRELIMS", "UPSC_MAINS", "UPPCS"]


def test_brief_ok(client):
    use_pipeline(FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)]))
    response = client.post("/brief", json={"topic": "Article 32", "mode": "UPSC_MAINS"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["mode"] == "UPSC_MAINS"
    assert body["brief"]["core_facts"][0]["source_ids"] == ["S1"]
    assert body["traps"]["mcqs"][0]["answer_index"] == 2


def test_brief_not_covered_is_a_normal_200(client):
    use_pipeline(FakeLLM([]), chunks=[])
    body = client.post("/brief", json={"topic": "Indus Valley"}).json()
    assert body["status"] == "not_covered" and body["brief"] is None


def test_topic_validation(client):
    assert client.post("/brief", json={"topic": " "}).status_code == 422
    assert client.post("/brief", json={"topic": "x" * 201}).status_code == 422
    assert client.post("/brief", json={"topic": "Article 32", "mode": "BOGUS"}).status_code == 422


def test_unusable_model_output_is_a_502(client):
    use_pipeline(FakeLLM(["bad", "bad"]))
    assert client.post("/brief", json={"topic": "Article 32"}).status_code == 502
