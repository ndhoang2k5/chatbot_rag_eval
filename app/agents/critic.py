from app.llm import OllamaClient, llm_client
from app.prompts import SYSTEM_CRITIC, build_critic_prompt, extract_final_answer


class CriticAgent:
    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or llm_client

    async def review(
        self, question: str, contexts: list[str], draft_answer: str
    ) -> tuple[str, str]:
        response = await self.client.generate(
            prompt=build_critic_prompt(question, contexts, draft_answer),
            system=SYSTEM_CRITIC,
            temperature=0.1,
        )
        final = extract_final_answer(response.content, draft_answer)
        return final, response.content
