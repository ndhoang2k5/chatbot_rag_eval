#!/usr/bin/env python3
"""Copy dữ liệu Salework vào chatbot_RAG/data/salework/."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402

FILES = (
    "products.json",
    "products_rag.jsonl",
    "training_chat.jsonl",
    "training_alpaca.jsonl",
    "training_stats.json",
    "summary.json",
)


def main() -> int:
    src = settings.salework_data_dir
    if not src.exists():
        print(f"ERROR: Không tìm thấy {src}")
        print("Đặt SALEWORK_DATA_DIR hoặc sửa app/config.py")
        return 1

    dest = ROOT / "data" / "salework"
    dest.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        source = src / name
        if not source.exists():
            print(f"SKIP (missing): {name}")
            continue
        target = dest / name
        shutil.copy2(source, target)
        print(f"Copied {name} -> {target}")

    print("\nDone. Next steps:")
    print("  set DATASET_PROFILE=salework")
    print("  python scripts/build_eval_salework.py --limit 500")
    print("  python scripts/build_index_salework.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
