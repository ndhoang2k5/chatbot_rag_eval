from app.llm import OllamaClient, llm_client
from app.pipelines.schemas import ChatMode, ChatResult
from app.prompts import resolve_system_prompt


class BaselinePipeline:
    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or llm_client

    async def run(self, question: str) -> ChatResult:
        response = await self.client.generate(
            prompt=question,
            system=resolve_system_prompt("baseline"),
            temperature=0.7,
        )
        return ChatResult(
            answer=response.content,
            mode=ChatMode.BASELINE,
            model=response.model,
        )
