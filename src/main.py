import asyncio
import structlog
import typer

from src.agent.orchestration import OrchestratorAgent
from src.config import settings
from src.logger import configure_logging

# Configure logging
configure_logging()
logger = structlog.get_logger()

app = typer.Typer(help="AI Research Agent CLI")


@app.command()
def research(
    query: str = typer.Argument(..., help="The research query to run."),
    model: str = typer.Option(
        None,
        help="LLM model to use (overrides settings)"
    ),
    max_steps: int = typer.Option(
        settings.max_steps,
        help="Max ReAct steps"
    ),
):
    """Run the AI research agent on a query."""

    try:
        # Always resolve model properly
        resolved_model = model or settings.resolve_model()

        logger.info("agent_starting", model=resolved_model)

        agent = OrchestratorAgent(
            model=resolved_model,
            max_steps=max_steps,
        )

        result = asyncio.run(agent.run(query))

        # Print cost breakdown
        agent.researcher.cost_tracker.print_cost_breakdown()

        if result and "answer" in result:
            print("\n=== FINAL ANSWER ===\n")
            print(result["answer"])

            if "metadata" in result:
                print("\n--- Metadata ---")
                print(result["metadata"])
        else:
            print("Agent returned None or invalid response")

    except Exception as e:
        logger.error("agent_crashed", error=str(e))
        print(f"\n❌ Agent crashed: {e}")


if __name__ == "__main__":
    app()