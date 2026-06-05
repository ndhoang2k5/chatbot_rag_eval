"""Chỉ số đánh giá cục bộ (không cần Ragas) — bổ sung cho báo cáo."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.eval.runner import PredictionRecord

_REFUSAL = re.compile(
    r"(không tìm thấy|khong tim thay|không có thông tin|xin lỗi.*không)",
    re.IGNORECASE,
)
_PRICE = re.compile(r"(\d{1,3}(?:[.,]\d{3})*)\s*(?:nghìn|ngàn|triệu|đ|vnd|k)", re.I)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower().strip())
    text = re.sub(r"\s+", " ", text)
    return text


def _tokens(text: str) -> set[str]:
    return set(_normalize(text).split())


def token_f1(prediction: str, reference: str) -> float:
    pred = _tokens(prediction)
    ref = _tokens(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    common = pred & ref
    if not common:
        return 0.0
    precision = len(common) / len(pred)
    recall = len(common) / len(ref)
    return 2 * precision * recall / (precision + recall)


def normalized_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if _normalize(prediction) == _normalize(reference) else 0.0


def contains_reference_substring(prediction: str, reference: str, min_len: int = 12) -> float:
    ref = _normalize(reference)
    pred = _normalize(prediction)
    if len(ref) < min_len:
        return 1.0 if ref in pred or pred in ref else 0.0
    # Lấy đoạn dài nhất trong ref (câu đầu) để so khớp mềm
    chunk = ref[: max(min_len, len(ref) // 2)]
    return 1.0 if chunk in pred else 0.0


def refusal_flag(answer: str) -> float:
    return 1.0 if _REFUSAL.search(answer) else 0.0


def price_mention_match(prediction: str, reference: str) -> float:
    ref_prices = _PRICE.findall(reference)
    if not ref_prices:
        return float("nan")
    pred_norm = _normalize(prediction)
    hits = sum(1 for p in ref_prices if p.replace(".", "") in pred_norm.replace(".", ""))
    return hits / len(ref_prices) if ref_prices else float("nan")


@dataclass
class LocalMetricSummary:
    mode: str
    prompt_style: str | None
    num_samples: int
    metrics: dict[str, float]


def compute_local_metrics(records: list[PredictionRecord]) -> LocalMetricSummary:
    valid = [r for r in records if not r.error and r.answer.strip()]
    if not valid:
        raise ValueError("No valid predictions for local metrics.")

    scores: dict[str, list[float]] = {
        "token_f1": [],
        "normalized_exact_match": [],
        "substring_match": [],
        "refusal_rate": [],
        "price_mention_match": [],
        "avg_answer_length": [],
    }

    for record in valid:
        scores["token_f1"].append(token_f1(record.answer, record.ground_truth))
        scores["normalized_exact_match"].append(
            normalized_exact_match(record.answer, record.ground_truth)
        )
        scores["substring_match"].append(
            contains_reference_substring(record.answer, record.ground_truth)
        )
        scores["refusal_rate"].append(refusal_flag(record.answer))
        pm = price_mention_match(record.answer, record.ground_truth)
        if pm == pm:  # not nan
            scores["price_mention_match"].append(pm)
        scores["avg_answer_length"].append(float(len(record.answer)))

    metrics = {
        key: sum(values) / len(values) for key, values in scores.items() if values
    }
    mode = valid[0].mode
    style = valid[0].prompt_style
    return LocalMetricSummary(
        mode=mode,
        prompt_style=style,
        num_samples=len(valid),
        metrics=metrics,
    )
