import re

from app.config import settings
from app.rag.store import RetrievedChunk, VectorStore, get_vector_store


class RetrieverAgent:
    def __init__(self, store: VectorStore | None = None) -> None:
        self.store = store or get_vector_store()

    def _keywords_from_plan(self, plan: str) -> str:
        for line in plan.splitlines():
            lower = line.lower()
            if "từ khóa" in lower or "tu khoa" in lower:
                part = line.split(":", 1)[-1].strip()
                if part:
                    return part
        return ""

    def retrieve(
        self,
        question: str,
        plan: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or settings.top_k
        keywords = self._keywords_from_plan(plan)
        query = question
        if keywords:
            cleaned = re.sub(r"[^\w\s,àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\-]", " ", keywords, flags=re.I)
            extra = " ".join(cleaned.replace(",", " ").split())
            if extra:
                query = f"{question} {extra}"

        return self.store.search(query, top_k=k)
