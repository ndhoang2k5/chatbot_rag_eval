from app.config import settings
from app.llm import OllamaClient, llm_client
from app.pipelines.schemas import ChatMode, ChatResult, SourceDocument
from app.prompts import (
    PromptStyle,
    build_rag_prompt,
    maybe_polish_customer_reply,
    resolve_system_prompt,
)
from app.rag.store import VectorStore, get_vector_store


class RAGPipeline:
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
        use_cot: bool = False,
    ) -> ChatResult:
        if not self.store.is_ready:
            raise FileNotFoundError(
                "RAG index chưa được xây dựng. Chạy: python scripts/build_index.py"
            )

        chunks = self.store.search(question, top_k=top_k or settings.top_k)
        if not chunks:
            return ChatResult(
                answer="Không tìm thấy tài liệu liên quan trong kho tri thức.",
                mode=ChatMode.RAG,
                model=settings.ollama_model,
                sources=[],
            )

        contexts = [chunk.text for chunk in chunks]
        prompt = build_rag_prompt(question, contexts, use_cot=use_cot)
        response = await self.client.generate(
            prompt=prompt,
            system=resolve_system_prompt("rag"),
            temperature=0.1,
        )

        sources = [
            SourceDocument(
                id=chunk.id,
                source=chunk.source,
                score=chunk.score,
                excerpt=chunk.text[:280] + ("..." if len(chunk.text) > 280 else ""),
            )
            for chunk in chunks
        ]

        return ChatResult(
            answer=maybe_polish_customer_reply(response.content),
            mode=ChatMode.RAG,
            model=response.model,
            prompt_style="chain_of_thought" if use_cot else "zero_shot",
            sources=sources,
            contexts=contexts,
        )
