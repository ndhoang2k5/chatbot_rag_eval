"""RAG + Self-Reflection + Self-Critique (Giai đoạn 6)."""

from app.config import settings
from app.llm import OllamaClient, llm_client
from app.pipelines.schemas import ChatMode, ChatResult, SourceDocument
from app.prompts import (
    SYSTEM_REASONING,
    build_critique_prompt,
    build_rag_draft_prompt,
    build_reflection_prompt,
    extract_reasoning_final,
    maybe_polish_customer_reply,
    resolve_system_prompt,
)
from app.rag.store import VectorStore, get_vector_store


class ReasoningPipeline:
    def __init__(
        self,
        client: OllamaClient | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self.client = client or llm_client
        self.store = store or get_vector_store()

    async def run(
        self,
        question: str,
        *,
        top_k: int | None = None,
    ) -> ChatResult:
        if not self.store.is_ready:
            raise FileNotFoundError(
                "RAG index chưa được xây dựng. Chạy: python scripts/build_index.py"
            )

        chunks = self.store.search(question, top_k=top_k or settings.top_k)
        if not chunks:
            return ChatResult(
                answer="Không tìm thấy tài liệu liên quan trong kho tri thức.",
                mode=ChatMode.RAG_REASONING,
                model=settings.ollama_model,
            )

        contexts = [chunk.text for chunk in chunks]
        sources = [
            SourceDocument(
                id=chunk.id,
                source=chunk.source,
                score=chunk.score,
                excerpt=chunk.text[:280] + ("..." if len(chunk.text) > 280 else ""),
            )
            for chunk in chunks
        ]

        draft_resp = await self.client.generate(
            prompt=build_rag_draft_prompt(question, contexts),
            system=resolve_system_prompt("rag"),
            temperature=0.1,
        )
        draft = draft_resp.content

        reflection_resp = await self.client.generate(
            prompt=build_reflection_prompt(question, contexts, draft),
            system=SYSTEM_REASONING,
            temperature=0.1,
        )
        reflection = reflection_resp.content

        critique_resp = await self.client.generate(
            prompt=build_critique_prompt(question, contexts, draft, reflection),
            system=SYSTEM_REASONING,
            temperature=0.1,
        )
        final_answer = extract_reasoning_final(critique_resp.content, draft)

        reasoning_trace = (
            f"[Bản nháp]\n{draft}\n\n"
            f"[Self-Reflection]\n{reflection}\n\n"
            f"[Self-Critique]\n{critique_resp.content}"
        )

        return ChatResult(
            answer=maybe_polish_customer_reply(final_answer),
            mode=ChatMode.RAG_REASONING,
            model=critique_resp.model,
            prompt_style="reflection_critique",
            sources=sources,
            contexts=contexts,
            reasoning=reasoning_trace,
        )
