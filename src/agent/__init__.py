from src.agent.base import BaseAgent
from src.agent.prompts import RESEARCHER_PROMPT, PLANNER_PROMPT
from src.config import settings
class OrchestratorAgent:
    def __init__(self, model: str = None, max_steps: int = 10):
        resolved_model = model or settings.model_name

        # Planner agent (no tools)
        self.planner = BaseAgent(
            model=resolved_model,
            max_steps=3,
            agent_name="Planner",
            system_prompt=PLANNER_PROMPT,
            tools=[],
        )

        # Researcher agent
        self.researcher = BaseAgent(
            model=resolved_model,
            max_steps=max_steps,
            agent_name="Researcher",
            system_prompt=RESEARCHER_PROMPT,
        )