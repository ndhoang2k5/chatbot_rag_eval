from app.llm import OllamaClient, llm_client
from app.prompts import build_answer_agent_prompt, resolve_system_prompt


class AnswerAgent:
    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or llm_client

    async def answer(
        self, question: str, contexts: list[str], plan: str
    ) -> tuple[str, str]:
        response = await self.client.generate(
            prompt=build_answer_agent_prompt(question, contexts, plan),
            system=resolve_system_prompt("rag"),
            temperature=0.1,
        )
        return response.content, response.model
