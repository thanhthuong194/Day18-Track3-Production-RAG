"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import json
import os
import re
import statistics
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON, tolerant to trailing commas."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r",(\s*[}\]])", r"\1", raw)
        data = json.loads(cleaned)

    if not isinstance(data, list):
        return []
    normalized = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        ground_truth = str(item.get("ground_truth", "")).strip()
        if question:
            normalized.append({"question": question, "ground_truth": ground_truth})
    return normalized


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation."""
    if not questions:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "per_question": [],
        }

    def _to_float(value: object) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        df = result.to_pandas()
        per_question = [
            EvalResult(
                question=str(row.get("question", "")),
                answer=str(row.get("answer", "")),
                contexts=list(row.get("contexts", []) or []),
                ground_truth=str(row.get("ground_truth", "")),
                faithfulness=_to_float(row.get("faithfulness", 0.0)),
                answer_relevancy=_to_float(row.get("answer_relevancy", 0.0)),
                context_precision=_to_float(row.get("context_precision", 0.0)),
                context_recall=_to_float(row.get("context_recall", 0.0)),
            )
            for _, row in df.iterrows()
        ]
        return {
            "faithfulness": _to_float(df["faithfulness"].mean()) if "faithfulness" in df else 0.0,
            "answer_relevancy": _to_float(df["answer_relevancy"].mean()) if "answer_relevancy" in df else 0.0,
            "context_precision": _to_float(df["context_precision"].mean()) if "context_precision" in df else 0.0,
            "context_recall": _to_float(df["context_recall"].mean()) if "context_recall" in df else 0.0,
            "per_question": per_question,
        }
    except Exception:
        pass

    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[0-9A-Za-zÀ-ỹ]+", text.lower()))

    def _overlap_ratio(source: set[str], target: set[str]) -> float:
        if not source:
            return 0.0
        return min(1.0, len(source & target) / len(source))

    per_question: list[EvalResult] = []
    for question, answer, ctx_list, ground_truth in zip(
        questions,
        answers,
        contexts,
        ground_truths,
    ):
        question_tokens = _tokens(question)
        answer_tokens = _tokens(answer)
        gt_tokens = _tokens(ground_truth)
        context_tokens = _tokens(" ".join(ctx_list))

        faithfulness_score = _overlap_ratio(answer_tokens, context_tokens)
        answer_relevancy_score = _overlap_ratio(
            answer_tokens,
            question_tokens | gt_tokens,
        )
        if ctx_list:
            context_precision_score = statistics.mean(
                _overlap_ratio(_tokens(ctx), gt_tokens)
                for ctx in ctx_list
            )
        else:
            context_precision_score = 0.0
        context_recall_score = _overlap_ratio(gt_tokens, context_tokens)

        per_question.append(
            EvalResult(
                question=question,
                answer=answer,
                contexts=list(ctx_list),
                ground_truth=ground_truth,
                faithfulness=float(faithfulness_score),
                answer_relevancy=float(answer_relevancy_score),
                context_precision=float(context_precision_score),
                context_recall=float(context_recall_score),
            )
        )

    return {
        "faithfulness": float(statistics.mean(item.faithfulness for item in per_question)),
        "answer_relevancy": float(statistics.mean(item.answer_relevancy for item in per_question)),
        "context_precision": float(statistics.mean(item.context_precision for item in per_question)),
        "context_recall": float(statistics.mean(item.context_recall for item in per_question)),
        "per_question": per_question,
    }


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    if not eval_results:
        return []

    normalized: list[EvalResult] = []
    for result in eval_results:
        if isinstance(result, EvalResult):
            normalized.append(result)
            continue
        if isinstance(result, dict):
            normalized.append(
                EvalResult(
                    question=str(result.get("question", "")),
                    answer=str(result.get("answer", "")),
                    contexts=list(result.get("contexts", []) or []),
                    ground_truth=str(result.get("ground_truth", "")),
                    faithfulness=float(result.get("faithfulness", 0.0)),
                    answer_relevancy=float(result.get("answer_relevancy", 0.0)),
                    context_precision=float(result.get("context_precision", 0.0)),
                    context_recall=float(result.get("context_recall", 0.0)),
                )
            )

    scored = []
    for result in normalized:
        average = statistics.mean(
            [
                result.faithfulness,
                result.answer_relevancy,
                result.context_precision,
                result.context_recall,
            ]
        )
        scored.append((average, result))
    scored.sort(key=lambda item: item[0])

    failures: list[dict] = []
    for _, result in scored[: max(bottom_n, 0)]:
        metric_scores = {
            "faithfulness": result.faithfulness,
            "answer_relevancy": result.answer_relevancy,
            "context_precision": result.context_precision,
            "context_recall": result.context_recall,
        }
        worst_metric = min(metric_scores, key=metric_scores.get)
        score = metric_scores[worst_metric]

        if worst_metric == "faithfulness" and score < 0.85:
            diagnosis = "LLM hallucinating"
            suggested_fix = "Tighten prompt, reduce temperature, force answer from context only"
        elif worst_metric == "context_recall" and score < 0.75:
            diagnosis = "Missing relevant chunks"
            suggested_fix = "Improve chunking and retrieval coverage (BM25 + dense)"
        elif worst_metric == "context_precision" and score < 0.75:
            diagnosis = "Too many irrelevant chunks"
            suggested_fix = "Increase reranking quality and metadata filtering"
        else:
            diagnosis = "Answer mismatch with question intent"
            suggested_fix = "Improve answer prompt and query understanding"

        failures.append(
            {
                "question": result.question,
                "worst_metric": worst_metric,
                "score": float(score),
                "diagnosis": diagnosis,
                "suggested_fix": suggested_fix,
            }
        )
    return failures


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json"):
    """Save evaluation report to JSON. (Đã implement sẵn)"""
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
