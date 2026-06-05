"""RAG + Multi-Agent: Planner → Retriever → Answer → Critic (Giai đoạn 7)."""

from app.agents import AnswerAgent, CriticAgent, PlannerAgent, RetrieverAgent
from app.config import settings
from app.pipelines.schemas import ChatMode, ChatResult, SourceDocument
from app.prompts import maybe_polish_customer_reply


class MultiAgentPipeline:
    def __init__(self) -> None:
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.answerer = AnswerAgent()
        self.critic = CriticAgent()

    async def run(
        self,
        question: str,
        *,
        top_k: int | None = None,
    ) -> ChatResult:
        if not self.retriever.store.is_ready:
            raise FileNotFoundError(
                "RAG index chưa được xây dựng. Chạy: python scripts/build_index.py"
            )

        plan = await self.planner.plan(question)
        chunks = self.retriever.retrieve(question, plan, top_k=top_k)

        if not chunks:
            return ChatResult(
                answer="Không tìm thấy tài liệu liên quan trong kho tri thức.",
                mode=ChatMode.MULTI_AGENT,
                model=settings.ollama_model,
                reasoning=f"[Planner]\n{plan}",
            )

        contexts = [chunk.text for chunk in chunks]
        draft, model = await self.answerer.answer(question, contexts, plan)
        final_answer, critic_notes = await self.critic.review(question, contexts, draft)

        sources = [
            SourceDocument(
                id=chunk.id,
                source=chunk.source,
                score=chunk.score,
                excerpt=chunk.text[:280] + ("..." if len(chunk.text) > 280 else ""),
            )
            for chunk in chunks
        ]

        reasoning_trace = (
            f"[Planner]\n{plan}\n\n"
            f"[Answer Agent — bản nháp]\n{draft}\n\n"
            f"[Critic]\n{critic_notes}"
        )

        return ChatResult(
            answer=maybe_polish_customer_reply(final_answer),
            mode=ChatMode.MULTI_AGENT,
            model=model,
            prompt_style="multi_agent",
            sources=sources,
            contexts=contexts,
            reasoning=reasoning_trace,
        )
