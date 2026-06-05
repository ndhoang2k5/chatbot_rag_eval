#!/usr/bin/env python3
"""Xây dựng FAISS index từ knowledge base."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.rag.store import VectorStore  # noqa: E402


def main() -> int:
    if not settings.knowledge_path.exists():
        print(f"Thiếu knowledge base: {settings.knowledge_path}")
        print("Chạy trước: python scripts/setup_data.py")
        return 1

    print(f"Embedding model: {settings.embedding_model}")
    print(f"Knowledge: {settings.knowledge_path}")
    store = VectorStore()
    count = store.build(settings.knowledge_path)
    print(f"Indexed {count} documents into {settings.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
