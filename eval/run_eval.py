"""Score a prompt version on a fixed test set.

Usage:
    python -m eval.run_eval --prompt-version v1
    python -m eval.run_eval --prompt-version v2 --topics eval/test_topics.json

Writes eval/results/<version>.json (full detail) and eval/results/<version>_manual_review.csv
(a sheet for rating trap quality and fact correctness by hand), and prints one markdown row
you can paste into the README comparison table.

What is automatic here, and what is not:
  * coverage decisions, JSON validity, citation validity and token use are measured by code
  * keyword recall is only a proxy for factual accuracy
  * trap quality and real factual correctness need a human: use the manual review CSV
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from preplens.config import get_settings
from preplens.pipeline import GenerationError, PrepLensPipeline
from preplens.schemas import BriefRequest, Mode


def keyword_recall(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lowered = text.lower()
    return sum(1 for k in keywords if k.lower() in lowered) / len(keywords)


def evaluate_topic(pipeline: PrepLensPipeline, item: dict) -> dict:
    mode = Mode(item.get("mode", "UPSC_PRELIMS"))
    expect_covered = bool(item.get("expect_covered", True))
    record: dict = {
        "topic": item["topic"],
        "mode": mode.value,
        "expect_covered": expect_covered,
        "status": "error",
        "llm_called": False,
        "json_first_try": None,
        "keyword_recall": 0.0 if expect_covered else None,
        "diagnostics": None,
        "traps": [],
    }
    try:
        response = pipeline.generate(BriefRequest(topic=item["topic"], mode=mode))
    except GenerationError as exc:
        record.update(llm_called=True, json_first_try=False, error=str(exc))
        return record

    diagnostics = response.diagnostics
    record["status"] = response.status
    record["diagnostics"] = diagnostics.model_dump()
    record["llm_called"] = diagnostics.input_tokens > 0
    record["json_first_try"] = (diagnostics.json_retries == 0) if record["llm_called"] else None

    if expect_covered and response.status == "ok" and response.brief:
        text = " ".join(f.statement for f in response.brief.core_facts)
        text += " " + response.brief.concept_explanation
        record["keyword_recall"] = keyword_recall(text, item.get("must_include", []))
    if response.traps:
        record["traps"] = [
            {"trap": t.trap, "why_it_is_a_trap": t.why_it_is_a_trap} for t in response.traps.traps
        ]
    return record


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarize(results: list[dict], prompt_version: str, model: str) -> dict:
    total = len(results)
    correct_decisions = sum(
        1
        for r in results
        if (r["expect_covered"] and r["status"] == "ok")
        or (not r["expect_covered"] and r["status"] == "not_covered")
    )
    called = [r for r in results if r["llm_called"]]
    first_try = sum(1 for r in called if r["json_first_try"] is True)
    with_diag = [r["diagnostics"] for r in results if r["diagnostics"] and r["llm_called"]]
    checked = sum(d["citations_checked"] for d in with_diag)
    dropped = sum(d["citations_dropped"] for d in with_diag)

    return {
        "prompt_version": prompt_version,
        "model": model,
        "topics": total,
        "coverage_decision_accuracy": round(correct_decisions / total, 4) if total else None,
        "json_first_try_rate": round(first_try / len(called), 4) if called else None,
        "generation_failures": sum(1 for r in results if r["status"] == "error"),
        "avg_keyword_recall": _mean([r["keyword_recall"] for r in results]),
        "citation_valid_rate": round(1 - dropped / checked, 4) if checked else None,
        "avg_input_tokens": _mean([d["input_tokens"] for d in with_diag]),
        "avg_output_tokens": _mean([d["output_tokens"] for d in with_diag]),
        "avg_cost_usd": _mean([d["estimated_cost_usd"] for d in with_diag]),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def markdown_row(s: dict) -> str:
    tokens = f"{s['avg_input_tokens']:.0f} / {s['avg_output_tokens']:.0f}" if s["avg_input_tokens"] is not None else "n/a"
    cost = f"${s['avg_cost_usd']:.4f}" if s["avg_cost_usd"] is not None else "n/a"
    return (
        f"| {s['prompt_version']} | {s['model']} | {s['topics']} | {_pct(s['coverage_decision_accuracy'])} "
        f"| {_pct(s['json_first_try_rate'])} | {_pct(s['avg_keyword_recall'])} "
        f"| {_pct(s['citation_valid_rate'])} | {tokens} | {cost} |"
    )


MARKDOWN_HEADER = (
    "| Prompt | Model | Topics | Coverage decisions | JSON first try | Keyword recall "
    "| Valid citations | Avg tokens (in / out) | Avg cost |\n"
    "|---|---|---|---|---|---|---|---|---|"
)


def write_outputs(results: list[dict], summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    version = summary["prompt_version"]
    (out_dir / f"{version}.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8"
    )
    with (out_dir / f"{version}_manual_review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["topic", "mode", "trap", "why_it_is_a_trap", "trap_quality_1_to_5", "factually_correct_y_n"]
        )
        for r in results:
            for t in r["traps"]:
                writer.writerow([r["topic"], r["mode"], t["trap"], t["why_it_is_a_trap"], "", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a PrepLens prompt version.")
    parser.add_argument("--prompt-version", default=None, help="Folder under preplens/prompts/")
    parser.add_argument("--topics", default="eval/test_topics.json")
    parser.add_argument("--out", default="eval/results")
    args = parser.parse_args(argv)

    # Imported here so the scoring helpers above can be tested without the SDKs installed.
    from preplens.factory import build_pipeline

    settings = get_settings()
    if args.prompt_version:
        settings = replace(settings, prompt_version=args.prompt_version)
    pipeline = build_pipeline(settings)

    items = json.loads(Path(args.topics).read_text(encoding="utf-8"))["topics"]
    results = []
    for item in items:
        print(f"Evaluating: {item['topic']} ({item.get('mode', 'UPSC_PRELIMS')})")
        results.append(evaluate_topic(pipeline, item))

    summary = summarize(results, settings.prompt_version, settings.model)
    write_outputs(results, summary, Path(args.out))
    print("\n" + MARKDOWN_HEADER + "\n" + markdown_row(summary))
    print(f"\nSaved to {args.out}/. Rate the traps in {summary['prompt_version']}_manual_review.csv by hand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
