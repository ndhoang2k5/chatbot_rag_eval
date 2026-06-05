from app.llm import OllamaClient, llm_client
from app.pipelines.schemas import ChatMode, ChatResult
from app.prompts import PromptStyle, build_prompt_message, resolve_system_prompt


class PromptPipeline:
    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or llm_client

    async def run(
        self,
        question: str,
        prompt_style: PromptStyle = PromptStyle.CHAIN_OF_THOUGHT,
    ) -> ChatResult:
        prompt = build_prompt_message(question, prompt_style)
        response = await self.client.generate(
            prompt=prompt,
            system=resolve_system_prompt("prompt"),
            temperature=0.3,
        )

        answer = response.content
        reasoning = None
        if prompt_style == PromptStyle.CHAIN_OF_THOUGHT and "Trả lời:" in answer:
            parts = answer.split("Trả lời:", maxsplit=1)
            reasoning = parts[0].replace("Suy luận:", "").strip()
            answer = parts[1].strip()

        return ChatResult(
            answer=answer,
            mode=ChatMode.PROMPT,
            model=response.model,
            prompt_style=prompt_style.value,
            reasoning=reasoning,
        )
