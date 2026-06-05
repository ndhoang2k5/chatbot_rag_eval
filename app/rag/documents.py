import json
import re
from pathlib import Path
from typing import Any

from app.config import settings

# Dòng nội bộ — không đưa vào prompt / nguồn hiển thị cho khách
_INTERNAL_CONTEXT_LINE = re.compile(
    r"^\s*(Giá vốn|Tồn kho tổng|Tồn theo kho)\s*:",
    re.IGNORECASE,
)


def sanitize_customer_context(text: str) -> str:
    """Bỏ giá vốn, tồn kho tổng, tồn theo kho (SaleworkWarehouse...) khỏi ngữ cảnh."""
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not _INTERNAL_CONTEXT_LINE.match(line)
    ]
    return "\n".join(lines)


def product_to_text(product: dict[str, Any]) -> str:
    price = product.get("price_vnd")
    price_text = f"{price:,} VND".replace(",", ".") if price is not None else "Không rõ"
    return (
        f"Sản phẩm: {product.get('name', '')}\n"
        f"Mã sản phẩm: {product.get('product_id', '')}\n"
        f"Danh mục: {product.get('category', '')}\n"
        f"Độ tuổi phù hợp: {product.get('age_range', '')}\n"
        f"Chất liệu: {product.get('material', '')}\n"
        f"Giá: {price_text}\n"
        f"Mô tả: {product.get('description', '')}\n"
        f"Hướng dẫn bảo quản: {product.get('care_instruction', '')}"
    )


def load_products(path: Path | None = None) -> list[dict[str, Any]]:
    knowledge_path = path or settings.knowledge_path
    with knowledge_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Knowledge base must be a JSON array of products.")
    return data


def build_document_corpus(path: Path | None = None) -> list[dict[str, str]]:
    knowledge_path = path or settings.knowledge_path
    if knowledge_path.suffix == ".jsonl":
        return build_document_corpus_from_rag_jsonl(knowledge_path)
    products = load_products(knowledge_path)
    documents: list[dict[str, str]] = []
    for product in products:
        product_id = str(product.get("product_id", ""))
        documents.append(
            {
                "id": product_id,
                "text": product_to_text(product),
                "source": product.get("name", product_id),
                "code": str(product.get("product_id", "")),
            }
        )
    return documents


def build_document_corpus_from_rag_jsonl(path: Path) -> list[dict[str, str]]:
    documents: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            name = str(meta.get("name") or row.get("code") or row.get("id", ""))
            documents.append(
                {
                    "id": str(row.get("id", "")),
                    "text": sanitize_customer_context(str(row.get("content", ""))),
                    "source": name,
                    "code": str(row.get("code") or meta.get("code") or ""),
                }
            )
    if not documents:
        raise ValueError(f"No documents loaded from {path}")
    return documents
