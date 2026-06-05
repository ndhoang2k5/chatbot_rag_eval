#!/usr/bin/env python3
"""Build FAISS index Salework từ products_rag.jsonl."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATASET_PROFILE", "salework")

from app.config import settings  # noqa: E402
from app.rag.store import VectorStore, reset_vector_store  # noqa: E402


def main() -> int:
    path = settings.salework_knowledge_jsonl
    if not path.exists():
        print(f"ERROR: {path} — chạy python scripts/import_salework_data.py")
        return 1

    reset_vector_store()
    store = VectorStore(
        index_dir=settings.salework_index_dir,
        knowledge_path=path,
    )
    count = store.build(path)
    print(f"Indexed {count} documents -> {settings.salework_index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
