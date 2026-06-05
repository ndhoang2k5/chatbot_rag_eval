from app.llm import OllamaClient, llm_client
from app.prompts import SYSTEM_PLANNER, build_planner_prompt


class PlannerAgent:
    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or llm_client

    async def plan(self, question: str) -> str:
        response = await self.client.generate(
            prompt=build_planner_prompt(question),
            system=SYSTEM_PLANNER,
            temperature=0.2,
        )
        return response.content
