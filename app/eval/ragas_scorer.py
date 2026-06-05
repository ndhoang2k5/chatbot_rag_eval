from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings
from app.eval.runner import PredictionRecord


@dataclass
class RagasScoreSummary:
    mode: str
    num_samples: int
    metrics: dict[str, float]


def _build_ragas_llm():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        num_ctx=8192,
    )


def _build_ragas_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _records_to_dataset_dict(records: list[PredictionRecord]) -> dict[str, list[Any]]:
    valid = [record for record in records if not record.error and record.answer.strip()]
    return {
        "question": [record.question for record in valid],
        "answer": [record.answer for record in valid],
        "contexts": [record.contexts if record.contexts else [""] for record in valid],
        "ground_truth": [record.ground_truth for record in valid],
    }


def _get_metrics(mode: str):
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    common = [answer_relevancy, answer_correctness]
    rag_modes = {"rag", "rag_reasoning", "multi_agent"}
    if mode in rag_modes:
        return common + [faithfulness, context_precision, context_recall]
    return common


def score_predictions(
    records: list[PredictionRecord],
    *,
    mode: str,
) -> RagasScoreSummary:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.run_config import RunConfig

    data = _records_to_dataset_dict(records)
    if not data["question"]:
        raise ValueError("No valid predictions to score (all empty or errored).")

    llm = _build_ragas_llm()
    embeddings = _build_ragas_embeddings()
    metrics = _get_metrics(mode)
    hf_dataset = Dataset.from_dict(data)
    run_config = RunConfig(timeout=300, max_retries=3, max_wait=30)

    result = evaluate(
        dataset=hf_dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    scores: dict[str, float] = {}
    if hasattr(result, "to_pandas"):
        df = result.to_pandas()
        for column in df.columns:
            if column in {
                "question",
                "answer",
                "contexts",
                "ground_truth",
                "user_input",
                "response",
                "reference",
            }:
                continue
            try:
                scores[column] = float(df[column].mean())
            except (TypeError, ValueError):
                continue
    elif isinstance(result, dict):
        for key, value in result.items():
            try:
                scores[str(key)] = float(value)
            except (TypeError, ValueError):
                continue

    return RagasScoreSummary(
        mode=mode,
        num_samples=len(data["question"]),
        metrics=scores,
    )


def save_summary(summary: RagasScoreSummary, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": summary.mode,
        "num_samples": summary.num_samples,
        "metrics": summary.metrics,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
