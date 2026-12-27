import pytest

from eval.run_eval import evaluate_topic, keyword_recall, markdown_row, summarize
from preplens.config import Settings
from preplens.pipeline import PrepLensPipeline
from tests.fakes import GOOD_BRIEF, GOOD_TRAPS, FakeLLM, FakeRetriever, make_chunk, reply


def test_keyword_recall():
    assert keyword_recall("Article 32 and Article 226 deal with writs", ["article 32", "226", "habeas"]) == pytest.approx(2 / 3)
    assert keyword_recall("anything", []) == 1.0


def test_evaluate_covered_topic_scores_recall_and_json():
    pipeline = PrepLensPipeline(
        FakeRetriever([make_chunk("S1"), make_chunk("S2")]),
        FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)]),
        Settings(),
    )
    record = evaluate_topic(
        pipeline,
        {"topic": "Article 32", "mode": "UPSC_PRELIMS", "expect_covered": True, "must_include": ["Article 32", "226"]},
    )
    assert record["status"] == "ok" and record["json_first_try"] is True
    assert record["keyword_recall"] == 1.0
    assert record["traps"][0]["trap"].startswith("High Courts")


def test_evaluate_uncovered_topic_is_a_correct_decision():
    pipeline = PrepLensPipeline(FakeRetriever([]), FakeLLM([]), Settings())
    record = evaluate_topic(pipeline, {"topic": "Indus Valley", "expect_covered": False})
    assert record["status"] == "not_covered" and record["llm_called"] is False


def test_evaluate_generation_failure_is_recorded_not_raised():
    pipeline = PrepLensPipeline(FakeRetriever([make_chunk("S1")]), FakeLLM(["bad", "bad"]), Settings())
    record = evaluate_topic(pipeline, {"topic": "Article 32", "expect_covered": True, "must_include": ["x"]})
    assert record["status"] == "error" and record["json_first_try"] is False
    assert record["keyword_recall"] == 0.0


def test_summarize_and_markdown_row():
    ok = PrepLensPipeline(
        FakeRetriever([make_chunk("S1"), make_chunk("S2")]),
        FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)]),
        Settings(),
    )
    none = PrepLensPipeline(FakeRetriever([]), FakeLLM([]), Settings())
    results = [
        evaluate_topic(ok, {"topic": "Article 32", "expect_covered": True, "must_include": ["Article 32"]}),
        evaluate_topic(none, {"topic": "Indus Valley", "expect_covered": False}),
    ]
    summary = summarize(results, "v1", "test-model")
    assert summary["topics"] == 2
    assert summary["coverage_decision_accuracy"] == 1.0
    assert summary["json_first_try_rate"] == 1.0
    assert summary["citation_valid_rate"] == 1.0
    assert summary["avg_keyword_recall"] == 1.0
    row = markdown_row(summary)
    assert row.startswith("| v1 | test-model | 2 | 100% |")
