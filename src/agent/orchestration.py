"""
Multi-agent orchestration layer.
Optimized + Production-safe
"""

import re
import ast
import operator

from src.agent.base import BaseAgent
from src.agent.prompts import RESEARCHER_PROMPT, PLANNER_PROMPT
from src.config import settings


# ─────────────────────────────────────────────────────────────
# 🔹 Smart Capital Knowledge Base
# ─────────────────────────────────────────────────────────────

CAPITALS = {
    "france": "Paris",
    "saudi arabia": "Riyadh",
    "germany": "Berlin",
    "italy": "Rome",
    "spain": "Madrid",
    "japan": "Tokyo",
    "egypt": "Cairo",
    "united states": "Washington, D.C.",
}


# ─────────────────────────────────────────────────────────────
# 🔹 Safe Math Evaluator (No eval)
# ─────────────────────────────────────────────────────────────

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval(expr: str):
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)

        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            else:
                raise ValueError("Invalid constant")

        elif isinstance(node, ast.BinOp):
            if type(node.op) not in SAFE_OPERATORS:
                raise ValueError("Unsupported operator")
            return SAFE_OPERATORS[type(node.op)](
                _eval(node.left), _eval(node.right)
            )

        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in SAFE_OPERATORS:
                raise ValueError("Unsupported operator")
            return SAFE_OPERATORS[type(node.op)](
                _eval(node.operand)
            )

        else:
            raise ValueError("Invalid math expression")

    parsed = ast.parse(expr, mode="eval")
    return _eval(parsed)


# ─────────────────────────────────────────────────────────────
# 🔹 Orchestrator
# ─────────────────────────────────────────────────────────────


class OrchestratorAgent:

    def __init__(self, model: str | None = None, max_steps: int = 10):
        resolved_model = model if model else settings.resolve_model()

        self.planner = BaseAgent(
            model=resolved_model,
            max_steps=3,
            agent_name="Planner",
            system_prompt=PLANNER_PROMPT,
            tools=[],
        )

        self.researcher = BaseAgent(
            model=resolved_model,
            max_steps=max_steps,
            agent_name="Researcher",
            system_prompt=RESEARCHER_PROMPT,
        )

    async def run(self, query: str) -> dict:

        query = query.strip()

        # 0️⃣ Smart Capital Detection
        capital_answer = self._detect_capital_question(query)
        if capital_answer:
            return self._instant_response(capital_answer)

        # 1️⃣ Safe Math
        if self._is_simple_math(query):
            try:
                result = safe_eval(query)
                return self._instant_response(str(result))
            except Exception:
                return self._instant_response("Invalid math expression")

        # 2️⃣ Simple Factual
        if self._is_simple_query(query):
            research_result = await self.researcher.run(query)
            return {
                "answer": research_result["answer"],
                "metadata": {
                    "planner_trace_id": None,
                    "researcher_trace_id": research_result["metadata"].get("trace_id"),
                    "total_steps": research_result["metadata"].get("total_steps"),
                },
            }

        # 3️⃣ Complex → Planner + Researcher
        planner_result = await self.planner.run(query)
        plan_text = planner_result["answer"]

        research_result = await self.researcher.run(
            f"Execute the following plan carefully:\n\n{plan_text}"
        )

        return {
            "answer": research_result["answer"],
            "metadata": {
                "planner_trace_id": planner_result["metadata"].get("trace_id"),
                "researcher_trace_id": research_result["metadata"].get("trace_id"),
                "total_steps": research_result["metadata"].get("total_steps"),
            },
        }

    # ─────────────────────────────────────────

    def _instant_response(self, answer: str):
        return {
            "answer": answer,
            "metadata": {
                "planner_trace_id": None,
                "researcher_trace_id": None,
                "total_steps": 0,
            },
        }

    def _detect_capital_question(self, query: str) -> str | None:
        query_lower = query.lower().strip()

        query_lower = query_lower.replace("?", "")
        query_lower = query_lower.replace("what's", "").replace("what is", "")
        query_lower = query_lower.replace("'s", "").strip()

        # Pattern 1: capital of X
        match = re.search(r"capital of ([a-zA-Z\s]+)", query_lower)
        if match:
            country = match.group(1).strip()
            if country in CAPITALS:
                return CAPITALS[country]

        # Pattern 2: X capital
        match2 = re.search(r"([a-zA-Z\s]+) capital", query_lower)
        if match2:
            country = match2.group(1).strip()
            if country in CAPITALS:
                return CAPITALS[country]

        return None

    def _is_simple_math(self, query: str) -> bool:
        pattern = r"^[0-9+\-*/ ().]+$"
        return bool(re.fullmatch(pattern, query))

    def _is_simple_query(self, query: str) -> bool:
        simple_keywords = [
            "what",
            "who",
            "when",
            "where",
            "population",
            "president",
            "founder",
        ]

        query_lower = query.lower()

        if len(query.split()) <= 8:
            return any(word in query_lower for word in simple_keywords)

        return False