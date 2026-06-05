from __future__ import annotations

from typing import Any

from app.pipelines.schemas import ChatMode, ChatResult
from app.prompts import PromptStyle


class ChatOrchestrator:
    """Khởi tạo pipeline theo từng mode để tránh load torch/RAG khi chưa cần."""

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}

    def _get(self, key: str, factory) -> Any:
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    async def chat(
        self,
        question: str,
        mode: ChatMode | str,
        *,
        prompt_style: PromptStyle | str = PromptStyle.CHAIN_OF_THOUGHT,
        top_k: int | None = None,
    ) -> ChatResult:
        resolved_mode = ChatMode(mode) if isinstance(mode, str) else mode
        resolved_style = (
            PromptStyle(prompt_style) if isinstance(prompt_style, str) else prompt_style
        )

        if resolved_mode == ChatMode.BASELINE:
            from app.pipelines.baseline import BaselinePipeline

            return await self._get("baseline", BaselinePipeline).run(question)

        if resolved_mode == ChatMode.PROMPT:
            from app.pipelines.prompt_engineering import PromptPipeline

            return await self._get("prompt", PromptPipeline).run(
                question, prompt_style=resolved_style
            )

        if resolved_mode == ChatMode.RAG:
            from app.pipelines.rag_pipeline import RAGPipeline

            use_cot = resolved_style == PromptStyle.CHAIN_OF_THOUGHT
            return await self._get("rag", RAGPipeline).run(
                question, top_k=top_k, use_cot=use_cot
            )

        if resolved_mode == ChatMode.RAG_REASONING:
            from app.pipelines.reasoning import ReasoningPipeline

            return await self._get("rag_reasoning", ReasoningPipeline).run(
                question, top_k=top_k
            )

        if resolved_mode == ChatMode.MULTI_AGENT:
            from app.pipelines.multi_agent import MultiAgentPipeline

            return await self._get("multi_agent", MultiAgentPipeline).run(
                question, top_k=top_k
            )

        raise ValueError(f"Unsupported chat mode: {resolved_mode}")


chat_orchestrator = ChatOrchestrator()
