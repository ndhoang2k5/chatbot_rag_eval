import json
from dataclasses import dataclass
from pathlib import Path

from app.config import settings


@dataclass
class EvalSample:
    question: str
    ground_truth: str


def load_eval_dataset(path: Path | None = None, limit: int | None = None) -> list[EvalSample]:
    eval_path = path or settings.active_eval_path
    samples: list[EvalSample] = []

    with eval_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", row.get("ground_truth", ""))).strip()
            if not question or not answer:
                continue
            samples.append(EvalSample(question=question, ground_truth=answer))
            if limit and len(samples) >= limit:
                break

    return samples
