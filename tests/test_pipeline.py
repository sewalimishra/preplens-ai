import copy

import pytest

from preplens.config import Settings
from preplens.pipeline import GenerationError, PrepLensPipeline, parse_json_object
from preplens.schemas import BriefRequest, Mode
from tests.fakes import GOOD_BRIEF, GOOD_TRAPS, FakeLLM, FakeRetriever, make_chunk, reply

REQUEST = BriefRequest(topic="Article 32", mode=Mode.UPSC_PRELIMS)
TWO_CHUNKS = [make_chunk("S1"), make_chunk("S2", "Article 226 lets High Courts issue writs for any purpose.")]


def build(llm: FakeLLM, chunks=None) -> PrepLensPipeline:
    return PrepLensPipeline(FakeRetriever(TWO_CHUNKS if chunks is None else chunks), llm, Settings())


# ---- JSON extraction --------------------------------------------------------


def test_parse_json_plain_fenced_and_chatty():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! Here it is: {"a": 1} Hope that helps.') == {"a": 1}


def test_parse_json_rejects_garbage():
    with pytest.raises(ValueError):
        parse_json_object("no json at all")


# ---- Happy path -------------------------------------------------------------


def test_full_pipeline_returns_brief_traps_and_diagnostics():
    llm = FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    response = build(llm).generate(REQUEST)

    assert response.status == "ok"
    assert len(response.brief.core_facts) == 2
    assert len(response.traps.traps) == 1 and len(response.traps.mcqs) == 1
    assert [s.label for s in response.sources] == ["S1", "S2"]
    d = response.diagnostics
    assert d.json_retries == 0 and d.citations_dropped == 0
    assert d.input_tokens == 200 and d.output_tokens == 100  # two calls, 100/50 each
    assert d.prompt_version == "v1"


def test_second_call_receives_the_brief_and_the_context():
    llm = FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    build(llm).generate(REQUEST)
    _, traps_user = llm.calls[1]
    assert "BRIEF (already written)" in traps_user
    assert "Article 32 gives the right to move the Supreme Court." in traps_user
    assert "[S2]" in traps_user


def test_mode_guidance_reaches_the_prompt():
    llm = FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    build(llm).generate(BriefRequest(topic="Article 32", mode=Mode.UPPCS))
    assert "UPPCS Prelims mode" in llm.calls[0][1]


# ---- Not covered ------------------------------------------------------------


def test_no_retrieved_chunks_means_not_covered_and_no_llm_call():
    llm = FakeLLM([])
    response = build(llm, chunks=[]).generate(REQUEST)
    assert response.status == "not_covered"
    assert response.brief is None and response.traps is None
    assert llm.calls == []  # nothing was sent to the model


def test_all_facts_uncited_means_not_covered():
    bad = copy.deepcopy(GOOD_BRIEF)
    for fact in bad["core_facts"]:
        fact["source_ids"] = ["S9"]  # label that was never retrieved
    llm = FakeLLM([reply(bad)])
    response = build(llm).generate(REQUEST)
    assert response.status == "not_covered"
    assert len(llm.calls) == 1  # trap stage is skipped
    assert response.diagnostics.items_dropped == 2


# ---- Citation checking ------------------------------------------------------


def test_invalid_citations_are_dropped_but_valid_ones_survive():
    brief = copy.deepcopy(GOOD_BRIEF)
    brief["core_facts"][0]["source_ids"] = ["S1", "S7"]  # S7 does not exist
    brief["core_facts"][1]["source_ids"] = []  # no citation at all
    llm = FakeLLM([reply(brief), reply(GOOD_TRAPS)])
    response = build(llm).generate(REQUEST)

    assert [f.source_ids for f in response.brief.core_facts] == [["S1"]]
    assert response.diagnostics.citations_dropped >= 1
    assert response.diagnostics.items_dropped >= 1


def test_uncited_explanation_is_blanked():
    brief = copy.deepcopy(GOOD_BRIEF)
    brief["explanation_source_ids"] = []
    llm = FakeLLM([reply(brief), reply(GOOD_TRAPS)])
    response = build(llm).generate(REQUEST)
    assert response.brief.concept_explanation == ""


def test_uncited_traps_and_mcqs_are_dropped():
    traps = copy.deepcopy(GOOD_TRAPS)
    traps["traps"][0]["source_ids"] = ["S5"]
    traps["mcqs"][0]["source_ids"] = []
    llm = FakeLLM([reply(GOOD_BRIEF), reply(traps)])
    response = build(llm).generate(REQUEST)
    assert response.traps.traps == [] and response.traps.mcqs == []
    assert response.traps.tricks  # tricks carry no citations and are kept


# ---- Invalid JSON handling --------------------------------------------------


def test_invalid_json_is_retried_once_then_succeeds():
    llm = FakeLLM(["this is not json", reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    response = build(llm).generate(REQUEST)
    assert response.status == "ok"
    assert response.diagnostics.json_retries == 1
    assert "not usable" in llm.calls[1][1]  # the retry tells the model what went wrong


def test_schema_violation_triggers_retry():
    wrong_shape = {"core_facts": "should be a list"}
    llm = FakeLLM([reply(wrong_shape), reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    response = build(llm).generate(REQUEST)
    assert response.diagnostics.json_retries == 1


def test_two_bad_brief_replies_raise_generation_error():
    llm = FakeLLM(["nope", "still nope"])
    with pytest.raises(GenerationError):
        build(llm).generate(REQUEST)


def test_trap_stage_failure_still_returns_the_brief():
    llm = FakeLLM([reply(GOOD_BRIEF), "bad", "worse"])
    response = build(llm).generate(REQUEST)
    assert response.status == "ok"
    assert response.brief is not None and response.traps is None
    assert response.diagnostics.traps_failed is True
    assert response.message


# ---- Cost -------------------------------------------------------------------


def test_cost_estimate_only_when_prices_are_set():
    llm = FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)])
    priced = PrepLensPipeline(
        FakeRetriever(TWO_CHUNKS), llm, Settings(price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    )
    cost = priced.generate(REQUEST).diagnostics.estimated_cost_usd
    assert cost == pytest.approx((200 * 3.0 + 100 * 15.0) / 1_000_000)

    unpriced = build(FakeLLM([reply(GOOD_BRIEF), reply(GOOD_TRAPS)]))
    assert unpriced.generate(REQUEST).diagnostics.estimated_cost_usd is None
