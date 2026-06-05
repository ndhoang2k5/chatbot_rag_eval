#!/usr/bin/env python3
"""Sao chép dữ liệu gốc vào thư mục data/ chuẩn của dự án."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCE_MAP = {
    ROOT / "cleaned(1).json": ROOT / "data" / "knowledge" / "products.json",
    ROOT / "eval_qa(1).jsonl": ROOT / "data" / "eval" / "eval_qa.jsonl",
    ROOT / "raw(1).json": ROOT / "data" / "raw" / "products_raw.json",
}


def main() -> int:
    copied = 0
    for source, target in SOURCE_MAP.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            print(f"[SKIP] Không tìm thấy: {source}")
            continue
        shutil.copy2(source, target)
        print(f"[OK] {source.name} -> {target.relative_to(ROOT)}")
        copied += 1

    if copied == 0:
        print("Không có file nguồn nào được sao chép.")
        return 1

    print(f"\nDone: copied {copied} file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
