#!/usr/bin/env python3
"""
Danh gia chatbot bang Ragas.

Buoc 1 - sinh cau tra loi (5 bien the):
  python scripts/run_eval_ragas.py --modes baseline prompt rag rag_reasoning multi_agent --limit 20

Buoc 2 - chi cham diem (da co file predictions):
  python scripts/run_eval_ragas.py --score-only --predictions results/predictions/rag_xxx.jsonl

Chay day du (sinh + cham):
  python scripts/run_eval_ragas.py --modes rag --limit 50 --score
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.eval.ragas_scorer import save_summary, score_predictions  # noqa: E402
from app.eval.runner import (  # noqa: E402
    default_predictions_path,
    generate_predictions,
    load_predictions,
    save_predictions,
)
from app.llm import llm_client  # noqa: E402
from app.pipelines.schemas import RAG_MODES, ChatMode  # noqa: E402
from app.prompts import PromptStyle  # noqa: E402


MODE_CONFIG = {
    "baseline": (ChatMode.BASELINE, PromptStyle.ZERO_SHOT),
    "prompt": (ChatMode.PROMPT, PromptStyle.CHAIN_OF_THOUGHT),
    "rag": (ChatMode.RAG, PromptStyle.CHAIN_OF_THOUGHT),
    "rag_reasoning": (ChatMode.RAG_REASONING, PromptStyle.CHAIN_OF_THOUGHT),
    "multi_agent": (ChatMode.MULTI_AGENT, PromptStyle.CHAIN_OF_THOUGHT),
}

RAG_MODE_NAMES = {m.value for m in RAG_MODES}


async def check_ollama() -> None:
    ok = await llm_client.health_check()
    if not ok:
        print("ERROR: Ollama is not running or model is missing.")
        print("  1) Install: powershell -File scripts/install_ollama.ps1")
        print("  2) Pull model: ollama pull", settings.ollama_model)
        print("  3) Start service and retry.")
        sys.exit(1)


async def run_generate(mode: str, limit: int | None, concurrency: int) -> Path:
    chat_mode, prompt_style = MODE_CONFIG[mode]
    print(f"[generate] mode={mode} limit={limit or 'all'} ...")
    records = await generate_predictions(
        chat_mode,
        prompt_style=prompt_style,
        limit=limit,
        concurrency=concurrency,
    )
    output = default_predictions_path(mode)
    save_predictions(records, output)

    errors = sum(1 for record in records if record.error)
    print(f"[generate] saved {len(records)} rows -> {output}")
    if errors:
        print(f"[generate] warnings: {errors} samples failed")
    return output


def run_score(predictions_path: Path, mode: str) -> Path:
    print(f"[score] loading {predictions_path} ...")
    records = load_predictions(predictions_path)
    summary = score_predictions(records, mode=mode)
    output = Path("results") / "scores" / f"{mode}_{predictions_path.stem}.json"
    save_summary(summary, output)

    print(f"[score] mode={summary.mode} samples={summary.num_samples}")
    for metric, value in sorted(summary.metrics.items()):
        print(f"  {metric}: {value:.4f}")
    print(f"[score] saved -> {output}")
    return output


async def main_async() -> int:
    parser = argparse.ArgumentParser(description="Ragas evaluation for chatbot modes")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODE_CONFIG.keys()),
        default=["rag"],
        help="Chatbot modes to evaluate",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max eval samples")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel Ollama calls")
    parser.add_argument(
        "--score",
        action="store_true",
        help="Run Ragas scoring after generation",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Only score an existing predictions file",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Predictions jsonl for --score-only",
    )
    parser.add_argument(
        "--mode",
        choices=list(MODE_CONFIG.keys()),
        default="rag",
        help="Mode name when using --score-only",
    )
    args = parser.parse_args()

    if args.score_only:
        if not args.predictions or not args.predictions.exists():
            print("ERROR: --score-only requires --predictions <file.jsonl>")
            return 1
        await check_ollama()
        run_score(args.predictions, args.mode)
        return 0

    await check_ollama()

    needs_index = any(m in RAG_MODE_NAMES for m in args.modes)
    if needs_index and not settings.index_exists:
        print("ERROR: RAG index missing. Run: python scripts/build_index.py")
        return 1

    all_summaries = []
    for mode in args.modes:
        pred_path = await run_generate(mode, args.limit, args.concurrency)
        if args.score:
            summary_path = run_score(pred_path, mode)
            all_summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))

    if all_summaries:
        compare_path = Path("results") / "scores" / "comparison.json"
        compare_path.parent.mkdir(parents=True, exist_ok=True)
        compare_path.write_text(
            json.dumps(all_summaries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[done] comparison -> {compare_path}")

    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
