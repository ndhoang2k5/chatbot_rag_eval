import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.eval.dataset import EvalSample, load_eval_dataset
from app.pipelines.orchestrator import chat_orchestrator
from app.pipelines.schemas import ChatMode
from app.prompts import PromptStyle


@dataclass
class PredictionRecord:
    id: int
    mode: str
    prompt_style: str | None
    question: str
    ground_truth: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    model: str = ""
    error: str | None = None


async def _run_one(
    sample_id: int,
    sample: EvalSample,
    mode: ChatMode,
    prompt_style: PromptStyle,
) -> PredictionRecord:
    try:
        result = await chat_orchestrator.chat(
            question=sample.question,
            mode=mode,
            prompt_style=prompt_style,
        )
        contexts = result.contexts or [source.excerpt for source in result.sources]

        return PredictionRecord(
            id=sample_id,
            mode=mode.value,
            prompt_style=result.prompt_style or prompt_style.value,
            question=sample.question,
            ground_truth=sample.ground_truth,
            answer=result.answer,
            contexts=contexts,
            model=result.model,
        )
    except Exception as exc:
        return PredictionRecord(
            id=sample_id,
            mode=mode.value,
            prompt_style=prompt_style.value,
            question=sample.question,
            ground_truth=sample.ground_truth,
            answer="",
            contexts=[],
            model=settings.ollama_model,
            error=str(exc),
        )


async def generate_predictions(
    mode: ChatMode,
    *,
    prompt_style: PromptStyle = PromptStyle.CHAIN_OF_THOUGHT,
    limit: int | None = None,
    concurrency: int = 1,
) -> list[PredictionRecord]:
    samples = load_eval_dataset(limit=limit)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _guarded(sample_id: int, sample: EvalSample) -> PredictionRecord:
        async with semaphore:
            return await _run_one(sample_id, sample, mode, prompt_style)

    tasks = [
        _guarded(index + 1, sample) for index, sample in enumerate(samples)
    ]
    return await asyncio.gather(*tasks)


def save_predictions(records: list[PredictionRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def load_predictions(path: Path) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(
                PredictionRecord(
                    id=int(row["id"]),
                    mode=str(row["mode"]),
                    prompt_style=row.get("prompt_style"),
                    question=str(row["question"]),
                    ground_truth=str(row["ground_truth"]),
                    answer=str(row.get("answer", "")),
                    contexts=list(row.get("contexts") or []),
                    model=str(row.get("model", "")),
                    error=row.get("error"),
                )
            )
    return records


def default_predictions_path(mode: str, *, tag: str = "") -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = f"{tag}_{mode}" if tag else mode
    return Path("results") / "predictions" / f"{prefix}_{timestamp}.jsonl"
