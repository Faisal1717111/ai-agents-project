"""
Production-Ready BaseAgent
Stable OpenRouter + LiteLLM integration
"""

import asyncio
import json
import time
from typing import Optional

import structlog
import litellm
from litellm import acompletion, completion_cost
from pydantic import ValidationError

from src.agent.prompts import DEFAULT_SYSTEM_PROMPT
from src.config import settings
from src.observability.loop_detector import AdvancedLoopDetector
from src.observability.tracer import AgentStep, AgentTracer, ToolCallRecord
from src.observability.cost_tracker import CostTracker
from src.tools.registry import registry

logger = structlog.get_logger()


# ─────────────────────────────────────────────────────────────
# 🔐 CONFIGURE LITELLM FOR OPENROUTER (CRITICAL FIX)
# ─────────────────────────────────────────────────────────────

litellm.openrouter_key = settings.openrouter_api_key
litellm.api_base = settings.openrouter_base_url


# ─────────────────────────────────────────────────────────────


class BaseAgent:
    def __init__(
        self,
        model: str | None = None,
        max_steps: int = 10,
        agent_name: str = "BaseAgent",
        verbose: bool = True,
        system_prompt: str | None = None,
        tools: list | None = None,
    ):
        # Always resolve model safely
        resolved_model = model or settings.resolve_model()

        if not resolved_model:
            raise RuntimeError("No model resolved. Check OPENROUTER_API_KEY.")

        self.model = resolved_model

        print(f"[{agent_name}] Using model → {self.model}")

        self.max_steps = max_steps
        self.agent_name = agent_name
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

        self.tools = tools if tools is not None else registry.get_all_tools()
        self.tools_schema = [tool.to_openai_schema() for tool in self.tools]

        self.tracer = AgentTracer(verbose=verbose)
        self.loop_detector = AdvancedLoopDetector()
        self.cost_tracker = CostTracker()

        self._trace_id: Optional[str] = None

    # ─────────────────────────────────────────────────────────────
    # TOOL EXECUTION
    # ─────────────────────────────────────────────────────────────

    async def _execute_tool(self, name: str, args: dict) -> str:
        loop_check = self.loop_detector.check_tool_call(
            name, json.dumps(args)
        )

        if loop_check.is_looping:
            return f"SYSTEM: {loop_check.message}"

        tool = registry.get_tool(name)
        if not tool:
            return f"Error: Tool '{name}' not found."

        try:
            result = await asyncio.to_thread(tool.execute, **args)
            return str(result)
        except ValidationError as e:
            return f"Validation error: {e}"
        except Exception as e:
            return f"{type(e).__name__}: {e}"

    # ─────────────────────────────────────────────────────────────
    # MAIN LOOP
    # ─────────────────────────────────────────────────────────────

    async def run(self, user_query: str) -> dict:

        self._trace_id = self.tracer.start_trace(
            self.agent_name,
            user_query,
        )

        self.cost_tracker.start_query(user_query)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_query},
        ]

        final_answer = None
        total_steps = 0

        try:
            for step in range(1, self.max_steps + 1):
                total_steps = step
                step_start = time.time()

                response = await acompletion(
                    model=self.model,
                    messages=messages,
                    tools=self.tools_schema if self.tools_schema else None,
                    temperature=0,
                )

                message = response.choices[0].message
                tool_calls = message.tool_calls or []

                # Always append assistant message
                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": message.tool_calls,
                    }
                )

                tool_records = []

                # ───────── TOOL CALLS ─────────
                if tool_calls:
                    for call in tool_calls:
                        name = call.function.name

                        try:
                            args = json.loads(call.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}

                        start_tool = time.time()
                        result = await self._execute_tool(name, args)
                        duration_ms = (time.time() - start_tool) * 1000

                        tool_records.append(
                            ToolCallRecord(
                                tool_name=name,
                                tool_input=args,
                                tool_output=result,
                                duration_ms=duration_ms,
                            )
                        )

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": result,
                            }
                        )

                else:
                    final_answer = message.content or "No response content."
                    self._log_step(
                        step,
                        response,
                        tool_records,
                        step_start,
                    )
                    break

                self._log_step(
                    step,
                    response,
                    tool_records,
                    step_start,
                )

            if final_answer is None:
                final_answer = "Max steps reached without final answer."

            self.tracer.end_trace(
                self._trace_id,
                final_answer,
            )

            self.cost_tracker.end_query()

            return {
                "answer": final_answer,
                "metadata": {
                    "trace_id": self._trace_id,
                    "total_steps": total_steps,
                },
            }

        except Exception as e:
            self.tracer.end_trace(
                self._trace_id,
                "",
                status="error",
                error=str(e),
            )
            raise

    # ─────────────────────────────────────────────────────────────
    # STEP LOGGER
    # ─────────────────────────────────────────────────────────────

    def _log_step(
        self,
        step: int,
        response,
        tool_records,
        step_start: float,
    ):
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0

        try:
            step_cost = completion_cost(completion_response=response)
        except Exception:
            step_cost = 0.0

        self.cost_tracker.log_completion(
            step_number=step,
            response=response,
            is_tool_call=bool(tool_records),
        )

        agent_step = AgentStep(
            step_number=step,
            reasoning=response.choices[0].message.content,
            tool_calls=tool_records,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=step_cost,
            duration_ms=(time.time() - step_start) * 1000,
        )

        self.tracer.log_step(self._trace_id, agent_step)