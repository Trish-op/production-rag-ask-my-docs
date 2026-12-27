import asyncio
import json
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from src.rag_pipeline import RAGPipeline

load_dotenv()

DATASET_PATH = Path("eval/golden_dataset.json")
REPORT_PATH = Path("eval/latest_report.json")

# Quality gates for CI
MIN_FAITHFULNESS = 0.85
MIN_ABSTENTION_ACCURACY = 0.90
MIN_CITATION_RATE = 0.90


def build_judge_llm():
    client = AsyncOpenAI(
        api_key=os.environ["GOOGLE_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    return llm_factory(
        "gemini-3.5-flash-lite",
        provider="openai",
        client=client,
    )


async def run_evaluation(prompt_version: str = "v1") -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    pipeline = RAGPipeline(prompt_version=prompt_version)
    faithfulness_metric = Faithfulness(llm=build_judge_llm())

    faithfulness_scores: list[float] = []
    abstention_hits = 0
    citation_hits = 0
    answerable_total = 0
    detailed_results = []

    print(f"Running offline evaluation on {len(dataset)} cases (prompt={prompt_version})...\n")

    for item in dataset:
        output = pipeline.ask(item["question"])
        expected_abstain = item["should_abstain"]
        actual_abstain = output["abstained"]

        abstain_correct = actual_abstain == expected_abstain
        if abstain_correct:
            abstention_hits += 1

        faith_score = None
        citation_correct = None

        if not expected_abstain:
            answerable_total += 1
            expected_src = item["expected_source"]
            citation_correct = (not actual_abstain) and any(
                expected_src in tag for tag in output["citations"]
            )
            if citation_correct:
                citation_hits += 1

            if not actual_abstain and output["contexts"]:
                result = await faithfulness_metric.ascore(
                    user_input=item["question"],
                    response=output["answer"],
                    retrieved_contexts=output["contexts"],
                )
                val = float(result.value)
                faith_score = 0.0 if math.isnan(val) else val
            else:
                faith_score = 0.0

            faithfulness_scores.append(faith_score)
            await asyncio.sleep(1)

        status = "OK" if abstain_correct else "FAIL"
        score_str = f"{faith_score:.2f}" if faith_score is not None else "N/A (abstain)"
        print(
            f"[{item['id']}] {status} | abstained={actual_abstain} "
            f"| faithfulness={score_str} | citations={output['citations']}"
        )

        detailed_results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "should_abstain": expected_abstain,
                "abstained": actual_abstain,
                "abstain_correct": abstain_correct,
                "citation_correct": citation_correct,
                "faithfulness": faith_score,
                "citations": output["citations"],
                "answer": output["answer"],
            }
        )

    avg_faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores)
        if faithfulness_scores
        else 0.0
    )
    abstention_accuracy = abstention_hits / len(dataset)
    citation_rate = citation_hits / answerable_total if answerable_total else 0.0

    passed = (
        avg_faithfulness >= MIN_FAITHFULNESS
        and abstention_accuracy >= MIN_ABSTENTION_ACCURACY
        and citation_rate >= MIN_CITATION_RATE
    )

    summary = {
        "prompt_version": prompt_version,
        "total_cases": len(dataset),
        "avg_faithfulness": round(avg_faithfulness, 4),
        "abstention_accuracy": round(abstention_accuracy, 4),
        "citation_rate": round(citation_rate, 4),
        "thresholds": {
            "min_faithfulness": MIN_FAITHFULNESS,
            "min_abstention_accuracy": MIN_ABSTENTION_ACCURACY,
            "min_citation_rate": MIN_CITATION_RATE,
        },
        "passed": passed,
        "results": detailed_results,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Evaluation Summary ---")
    print(f"Faithfulness       : {avg_faithfulness:.4f} (threshold >= {MIN_FAITHFULNESS})")
    print(f"Abstention Accuracy: {abstention_accuracy:.4f} (threshold >= {MIN_ABSTENTION_ACCURACY})")
    print(f"Citation Rate      : {citation_rate:.4f} (threshold >= {MIN_CITATION_RATE})")
    print(f"Quality Gate       : {'PASSED' if passed else 'FAILED'}")
    print(f"Saved detailed report to {REPORT_PATH}")

    return 0 if passed else 1


if __name__ == "__main__":
    exit_code = asyncio.run(run_evaluation(prompt_version="v1"))
    sys.exit(exit_code)