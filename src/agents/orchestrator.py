"""
Track 1 - Agent Orchestrator
Manages the multi-agent pipeline with state management and context propagation.
"""

from __future__ import annotations

import json
import os
import yaml
from datetime import datetime
from typing import Any

from src.agents.base import AgentContext, AgentStatus
from src.agents.router_agent import RouterAgent
from src.agents.retriever_agent import RetrieverAgent
from src.agents.reasoning_agent import ReasoningAgent
from src.agents.validation_agent import ValidationAgent
from src.security.guardrails import GuardrailsEngine
from src.llmops.prompt_manager import PromptManager
from src.reporting.metrics_collector import MetricsCollector


class AgentOrchestrator:
    """
    Orchestrates the multi-agent pipeline:
    Router -> Retriever -> Reasoning -> Validation

    Supports:
    - State management across agents
    - Context propagation
    - Retry logic with max iterations
    - Fallback to human review
    - Full audit trail
    """

    def __init__(self, config_path: str = "config/agent_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        agent_cfg = self.config["agents"]
        orch_cfg = self.config["orchestration"]

        self.router = RouterAgent(agent_cfg["router"])
        self.retriever = RetrieverAgent(agent_cfg["retriever"])
        self.reasoner = ReasoningAgent(agent_cfg["reasoning"])
        self.validator = ValidationAgent(agent_cfg["validation"])

        self.guardrails = GuardrailsEngine(self.config.get("guardrails", {}))
        self.prompt_manager = PromptManager()
        self.metrics = MetricsCollector()

        self.max_iterations = orch_cfg.get("max_iterations", 3)
        self.fallback_confidence = orch_cfg.get("fallback_confidence", 0.5)

    def process_ticket(self, ticket_id: str, ticket_text: str) -> dict[str, Any]:
        """Process a single ticket through the full agent pipeline."""
        self.metrics.record_event("pipeline_start", {"ticket_id": ticket_id})

        # Step 0: Input guardrails
        guard_result = self.guardrails.check_input(ticket_text)
        if not guard_result["safe"]:
            self.metrics.record_event("guardrail_blocked", {
                "ticket_id": ticket_id,
                "reason": guard_result["reason"],
            })
            return {
                "ticket_id": ticket_id,
                "status": "blocked",
                "reason": guard_result["reason"],
            }

        # Initialize context
        context = AgentContext(ticket_id=ticket_id, ticket_text=ticket_text)

        # Step 1: Route
        context = self.router.execute(context)

        # Check if confidence is too low for automation
        if context.confidence < self.fallback_confidence:
            self.metrics.record_event("fallback_to_human", {
                "ticket_id": ticket_id,
                "confidence": context.confidence,
            })
            return self._build_result(context, "escalated_low_confidence")

        # Step 2: Retrieve
        context = self.retriever.execute(context)

        # Iterative generation + validation loop
        for iteration in range(self.max_iterations):
            # Step 3: Generate
            context = self.reasoner.execute(context)

            # Step 4: Validate
            context = self.validator.execute(context)

            if context.validation_result.get("passed", False):
                # Step 5: Output guardrails
                output_guard = self.guardrails.check_output(context.draft_response)
                if not output_guard["safe"]:
                    context.metadata["output_guardrail"] = output_guard
                    return self._build_result(context, "blocked_output_guardrail")

                self.metrics.record_event("pipeline_success", {
                    "ticket_id": ticket_id,
                    "iterations": iteration + 1,
                })
                return self._build_result(context, "success")

        # Max iterations reached without passing validation
        self.metrics.record_event("pipeline_max_iterations", {
            "ticket_id": ticket_id,
        })
        return self._build_result(context, "escalated_validation_failed")

    def process_batch(self, tickets: list[dict[str, str]]) -> list[dict[str, Any]]:
        """Process a batch of tickets."""
        results = []
        for ticket in tickets:
            result = self.process_ticket(
                ticket_id=ticket["ticket_id"],
                ticket_text=ticket["body"],
            )
            results.append(result)
        return results

    def _build_result(self, context: AgentContext, status: str) -> dict[str, Any]:
        """Build the final result dictionary."""
        return {
            "ticket_id": context.ticket_id,
            "status": status,
            "category": context.category,
            "confidence": context.confidence,
            "response": context.draft_response,
            "validation": context.validation_result,
            "articles_used": len(context.retrieved_context),
            "trace": context.trace,
            "metadata": context.metadata,
            "timestamp": datetime.now().isoformat(),
        }


def run_demo() -> None:
    """Run a demo of the agent pipeline with sample tickets."""
    # Ensure data exists
    from src.data_engineering.simulate_data import generate_all_data
    if not os.path.exists("data/raw/knowledge_base.json"):
        generate_all_data(n_tickets=100)

    orchestrator = AgentOrchestrator()

    sample_tickets = [
        {
            "ticket_id": "TKT-DEMO-001",
            "body": "I was charged twice for my subscription this month. Order #123456. Please refund.",
        },
        {
            "ticket_id": "TKT-DEMO-002",
            "body": "The application crashes every time I try to export a PDF report.",
        },
        {
            "ticket_id": "TKT-DEMO-003",
            "body": "I've been waiting 5 days for a response. This is unacceptable service.",
        },
        {
            "ticket_id": "TKT-DEMO-004",
            "body": "What's the difference between the Pro and Enterprise plans?",
        },
    ]

    print("=" * 70)
    print("  Multi-Agent Pipeline Demo")
    print("=" * 70)

    for ticket in sample_tickets:
        print(f"\n{'─'*70}")
        print(f"Processing: {ticket['ticket_id']}")
        print(f"Text: {ticket['body'][:80]}...")
        print(f"{'─'*70}")

        result = orchestrator.process_ticket(ticket["ticket_id"], ticket["body"])

        print(f"\nStatus: {result['status']}")
        print(f"Category: {result['category']} (confidence: {result['confidence']:.2f})")
        print(f"Articles used: {result['articles_used']}")
        if result.get("validation"):
            print(f"Validation: {result['validation'].get('overall_score', 'N/A')}")
        print(f"\nResponse preview:\n{result['response'][:200]}...")

    # Save results
    os.makedirs("data/agent_results", exist_ok=True)
    results = orchestrator.process_batch(sample_tickets)
    with open("data/agent_results/demo_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n\nResults saved to data/agent_results/demo_results.json")


if __name__ == "__main__":
    run_demo()
