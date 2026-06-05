#!/usr/bin/env python3
"""Tạo eval_salework.jsonl từ training_chat.jsonl (câu hỏi khách + câu trả lời chuẩn)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402


def extract_pairs(path: Path) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = row.get("messages") or []
            user_msg = ""
            assistant_msg = ""
            for msg in messages:
                role = msg.get("role")
                content = str(msg.get("content", "")).strip()
                if role == "user" and content and not user_msg:
                    user_msg = content
                elif role == "assistant" and content:
                    assistant_msg = content
            if user_msg and assistant_msg and len(user_msg) >= 8:
                pairs.append({"question": user_msg, "ground_truth": assistant_msg})
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=settings.salework_eval_path)
    args = parser.parse_args()

    training = settings.salework_training_path
    if not training.exists():
        training = settings.salework_data_dir / "training_chat.jsonl"
    if not training.exists():
        print(f"ERROR: Không có {training}. Chạy import_salework_data.py trước.")
        return 1

    pairs = extract_pairs(training)
    random.seed(args.seed)
    random.shuffle(pairs)
    selected = pairs[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in selected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(selected)} samples -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
