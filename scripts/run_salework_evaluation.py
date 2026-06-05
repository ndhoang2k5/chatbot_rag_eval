#!/usr/bin/env python3
"""
Đánh giá bộ dữ liệu Salework mới:
- So sánh Baseline (không prompt) vs Prompt (zero-shot / few-shot / CoT)
- Tùy chọn: RAG, Reasoning, Multi-Agent
- Chỉ số: Ragas + local (token F1, EM, refusal rate, ...)

Chuẩn bị:
  python scripts/import_salework_data.py
  python scripts/build_eval_salework.py --limit 500
  python scripts/build_index_salework.py
  powershell -File scripts/create_ollama_salework_model.ps1   # tùy chọn

Chạy mẫu:
  python scripts/run_salework_evaluation.py --limit 50 --prompt-only

Chạy đầy đủ + Ragas:
  python scripts/run_salework_evaluation.py --limit 500 --all-modes --score
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Giảm peak RAM khi import (tránh load CUDA DLL nếu không dùng GPU)
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["DATASET_PROFILE"] = "salework"

from app.config import settings  # noqa: E402
from app.eval.local_metrics import compute_local_metrics  # noqa: E402
from app.eval.ragas_scorer import save_summary, score_predictions  # noqa: E402
from app.eval.runner import (  # noqa: E402
    default_predictions_path,
    generate_predictions,
    load_predictions,
    save_predictions,
)
from app.llm import llm_client  # noqa: E402
from app.pipelines.schemas import ChatMode  # noqa: E402
from app.prompts import PromptStyle  # noqa: E402
from app.rag.store import reset_vector_store  # noqa: E402

PROMPT_VARIANTS = [
    ("baseline", ChatMode.BASELINE, None),
    ("prompt_zero_shot", ChatMode.PROMPT, PromptStyle.ZERO_SHOT),
    ("prompt_few_shot", ChatMode.PROMPT, PromptStyle.FEW_SHOT),
    ("prompt_cot", ChatMode.PROMPT, PromptStyle.CHAIN_OF_THOUGHT),
]

FULL_MODES = PROMPT_VARIANTS + [
    ("rag", ChatMode.RAG, PromptStyle.CHAIN_OF_THOUGHT),
    ("rag_reasoning", ChatMode.RAG_REASONING, PromptStyle.CHAIN_OF_THOUGHT),
    ("multi_agent", ChatMode.MULTI_AGENT, PromptStyle.CHAIN_OF_THOUGHT),
]

STATE_PATH = Path("results") / "scores" / "salework_eval_state.json"


def _count_valid_predictions(path: Path) -> int:
    records = load_predictions(path)
    return sum(1 for r in records if not r.error and r.answer.strip())


def _latest_prediction_path(variant: str) -> Path | None:
    pred_dir = Path("results") / "predictions"
    files = sorted(
        pred_dir.glob(f"salework_{variant}_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def _usable_prediction_path(variant: str, limit: int) -> Path | None:
    """File mới nhất chỉ dùng resume nếu đủ câu trả lời hợp lệ (không lỗi, có answer)."""
    pred_dir = Path("results") / "predictions"
    files = sorted(
        pred_dir.glob(f"salework_{variant}_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in files:
        if _count_valid_predictions(path) >= limit:
            return path
    return None


def _ragas_score_path(variant: str, pred_path: Path) -> Path:
    return Path("results") / "scores" / f"salework_{variant}_{pred_path.stem}.json"


def _summary_from_predictions(path: Path, variant: str, mode: ChatMode, style) -> dict:
    records = load_predictions(path)
    local = compute_local_metrics(records)
    return {
        "variant": variant,
        "mode": mode.value,
        "prompt_style": style.value if style else None,
        "predictions": str(path),
        "num_samples": local.num_samples,
        "local_metrics": local.metrics,
        "resumed": True,
    }


def _load_state() -> dict | None:
    if not STATE_PATH.exists():
        return None
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _save_state(
    results: list[dict],
    *,
    limit: int,
    score: bool,
    variants: list[tuple],
) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "salework",
        "limit": limit,
        "score": score,
        "variant_names": [v[0] for v in variants],
        "completed": results,
    }
    STATE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def check_ollama() -> None:
    from app.config import settings

    url = settings.ollama_base_url.rstrip("/")
    model = settings.ollama_model
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{url}/api/tags")
            if response.status_code != 200:
                print(f"ERROR: Ollama trả mã {response.status_code} tại {url}")
                sys.exit(1)
            names = {m.get("name", "") for m in response.json().get("models", [])}
            # Ollama có thể trả "qwen2.5:3b" hoặc "qwen2.5:3b:latest"
            if not any(n == model or n.startswith(f"{model}:") or model in n for n in names):
                print(f"ERROR: Chưa có model '{model}' trong Ollama.")
                print(f"  Các model hiện có: {', '.join(sorted(names)) or '(trống)'}")
                print(f"  Chạy: ollama pull {model}")
                sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Không kết nối được Ollama tại {url}")
        print(f"  Chi tiết: {exc}")
        print("  1) Mở app Ollama (Windows) hoặc chạy: ollama serve")
        print(f"  2) Tải model: ollama pull {model}")
        print(f"  3) Kiểm tra: curl {url}/api/tags")
        sys.exit(1)


async def run_variant(
    name: str,
    mode: ChatMode,
    style: PromptStyle | None,
    limit: int | None,
    concurrency: int,
) -> tuple[Path, dict]:
    reset_vector_store()
    print(f"[generate] {name} ...")
    records = await generate_predictions(
        mode,
        prompt_style=style or PromptStyle.ZERO_SHOT,
        limit=limit,
        concurrency=concurrency,
    )
    out = default_predictions_path(name, tag="salework")
    save_predictions(records, out)
    valid_n = sum(1 for r in records if not r.error and r.answer.strip())
    failed_n = len(records) - valid_n
    if valid_n == 0:
        sample_err = next((r.error for r in records if r.error), "unknown")
        raise RuntimeError(
            f"{name}: 0/{len(records)} câu thành công (lỗi: {sample_err}). "
            f"File lưu tại {out} — xóa hoặc bỏ qua khi --resume. "
            "Nếu thấy WinError 1455: khởi động lại máy, tăng file phân trang Windows, "
            "đóng Chrome/Ollama thừa rồi chạy lại."
        )
    if failed_n:
        print(f"WARN: {name}: {failed_n}/{len(records)} câu lỗi, metric trên {valid_n} câu OK.")
    local = compute_local_metrics(records)
    return out, {
        "variant": name,
        "mode": mode.value,
        "prompt_style": style.value if style else None,
        "predictions": str(out),
        "num_samples": local.num_samples,
        "local_metrics": local.metrics,
    }


def run_ragas(path: Path, mode_name: str) -> dict:
    records = load_predictions(path)
    rag_mode = mode_name.replace("prompt_", "prompt")
    if rag_mode.startswith("prompt_"):
        rag_mode = "prompt"
    if "rag_reasoning" in mode_name:
        rag_mode = "rag_reasoning"
    elif mode_name == "rag":
        rag_mode = "rag"
    elif mode_name == "multi_agent":
        rag_mode = "multi_agent"
    elif mode_name == "baseline":
        rag_mode = "baseline"
    elif "prompt" in mode_name:
        rag_mode = "prompt"
    summary = score_predictions(records, mode=rag_mode)
    out = Path("results") / "scores" / f"salework_{mode_name}_{path.stem}.json"
    save_summary(summary, out)
    return {"ragas_metrics": summary.metrics, "ragas_path": str(out)}


def build_prompt_comparison(rows: list[dict]) -> dict:
    baseline = next((r for r in rows if r["variant"] == "baseline"), None)
    base_f1 = baseline["local_metrics"].get("token_f1", 0) if baseline else 0
    base_ac = baseline.get("ragas_metrics", {}).get("answer_correctness") if baseline else None

    improvements = []
    for row in rows:
        if row["variant"] == "baseline":
            continue
        if not row["variant"].startswith("prompt_"):
            continue
        f1 = row["local_metrics"].get("token_f1", 0)
        delta_f1 = ((f1 - base_f1) / base_f1 * 100) if base_f1 else 0
        entry = {
            "variant": row["variant"],
            "token_f1": f1,
            "delta_token_f1_pct_vs_baseline": round(delta_f1, 2),
        }
        if baseline and "ragas_metrics" in row and "ragas_metrics" in baseline:
            ac = row["ragas_metrics"].get("answer_correctness")
            if ac is not None and base_ac:
                entry["answer_correctness"] = ac
                entry["delta_correctness_pct"] = round((ac - base_ac) / base_ac * 100, 2)
        improvements.append(entry)
    return {"baseline": baseline, "prompt_improvements": improvements}


async def _process_variant(
    name: str,
    mode: ChatMode,
    style: PromptStyle | None,
    *,
    limit: int,
    concurrency: int,
    score: bool,
    resume: bool,
) -> dict:
    pred_path = _usable_prediction_path(name, limit) if resume else None
    need_generate = True
    summary: dict | None = None

    if resume and pred_path:
        need_generate = False
        print(f"[resume] {name}: dùng predictions có sẵn -> {pred_path}")
        summary = _summary_from_predictions(pred_path, name, mode, style)

    if need_generate:
        pred_path, summary = await run_variant(name, mode, style, limit, concurrency)

    assert pred_path is not None and summary is not None
    ragas_path = _ragas_score_path(name, pred_path)
    if score:
        if resume and ragas_path.exists():
            print(f"[resume] {name}: Ragas đã có -> {ragas_path}")
            data = json.loads(ragas_path.read_text(encoding="utf-8"))
            summary["ragas_metrics"] = data.get("metrics", {})
            summary["ragas_path"] = str(ragas_path)
        else:
            try:
                summary.update(run_ragas(pred_path, name))
            except Exception as exc:
                summary["ragas_error"] = str(exc)
    return summary


async def main_async() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--score", action="store_true", help="Chạy Ragas (lâu)")
    parser.add_argument("--prompt-only", action="store_true", help="Chỉ baseline + 3 prompt")
    parser.add_argument("--all-modes", action="store_true", help="Cả 7 biến thể")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Bỏ qua mode đã có đủ predictions (và Ragas nếu --score); chạy tiếp phần còn lại",
    )
    args = parser.parse_args()

    if not settings.salework_eval_path.exists():
        print("ERROR: Chưa có eval_salework.jsonl — build_eval_salework.py")
        return 1
    if not settings.salework_index_exists and not args.prompt_only:
        print("WARN: Chưa build index Salework — RAG modes sẽ lỗi.")

    await check_ollama()
    variants = PROMPT_VARIANTS if args.prompt_only else FULL_MODES
    if not args.prompt_only and not args.all_modes:
        variants = PROMPT_VARIANTS + [
            ("rag", ChatMode.RAG, PromptStyle.CHAIN_OF_THOUGHT),
        ]

    if args.resume:
        prev = _load_state()
        if prev and prev.get("limit") != args.limit:
            print(
                f"WARN: --resume với limit={args.limit} khác state cũ limit={prev.get('limit')}"
            )

    results: list[dict] = []
    for name, mode, style in variants:
        try:
            summary = await _process_variant(
                name,
                mode,
                style,
                limit=args.limit,
                concurrency=args.concurrency,
                score=args.score,
                resume=args.resume,
            )
            results.append(summary)
            _save_state(
                results,
                limit=args.limit,
                score=args.score,
                variants=variants,
            )
        except KeyboardInterrupt:
            print(f"\n[paused] Dừng tại variant={name}. Chạy tiếp:")
            print(
                "  python scripts/run_salework_evaluation.py "
                f"--limit {args.limit} --score --resume"
                + (" --all-modes" if args.all_modes else "")
                + (" --prompt-only" if args.prompt_only else "")
            )
            return 130

    comparison = {
        "dataset": "salework",
        "num_eval_samples": args.limit,
        "variants": results,
        "prompt_vs_baseline": build_prompt_comparison(results),
    }
    out_path = Path("results") / "scores" / "salework_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {out_path}")

    pb = comparison["prompt_vs_baseline"]["prompt_improvements"]
    if pb:
        print("\n=== Prompt vs Baseline (token_f1) ===")
        for row in pb:
            print(
                f"  {row['variant']}: F1={row['token_f1']:.4f} "
                f"({row['delta_token_f1_pct_vs_baseline']:+.1f}% vs baseline)"
            )
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
