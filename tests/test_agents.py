"""Tests for the multi-agent system."""

import os
import json
import pytest

from src.agents.base import AgentContext, AgentStatus, ToolInvocation
from src.agents.router_agent import RouterAgent
from src.agents.retriever_agent import RetrieverAgent
from src.agents.reasoning_agent import ReasoningAgent
from src.agents.validation_agent import ValidationAgent


@pytest.fixture
def router():
    return RouterAgent({
        "categories": [
            "billing", "technical_support", "account_management",
            "product_inquiry", "complaint",
        ],
    })


@pytest.fixture
def retriever(tmp_path):
    kb_path = tmp_path / "kb.json"
    kb_path.write_text(json.dumps([
        {
            "id": "KB001",
            "title": "Billing Policy",
            "category": "billing",
            "content": "Refunds are processed within 5-7 business days. "
                       "Duplicate charges are automatically refunded.",
        },
        {
            "id": "KB002",
            "title": "API Errors",
            "category": "technical_support",
            "content": "500 errors indicate server-side issues. "
                       "Check rate limits and API version compatibility.",
        },
    ]))
    return RetrieverAgent(
        {"top_k": 5, "rerank": True, "rerank_top_n": 2, "similarity_threshold": 0.1},
        kb_path=str(kb_path),
    )


@pytest.fixture
def reasoner():
    return ReasoningAgent({"max_tokens": 512})


@pytest.fixture
def validator():
    return ValidationAgent({
        "confidence_threshold": 0.7,
        "checks": ["relevance_score", "hallucination_check",
                    "toxicity_check", "pii_check", "confidence_threshold"],
    })


class TestRouterAgent:

    def test_classifies_billing(self, router):
        ctx = AgentContext(ticket_id="T1", ticket_text="I was charged twice for my subscription")
        result = router.execute(ctx)
        assert result.category == "billing"
        assert result.confidence > 0.0

    def test_classifies_technical(self, router):
        ctx = AgentContext(ticket_id="T2", ticket_text="API returns 500 error intermittently")
        result = router.execute(ctx)
        assert result.category == "technical_support"

    def test_classifies_complaint(self, router):
        ctx = AgentContext(ticket_id="T3", ticket_text="I've been waiting 5 days, this is unacceptable")
        result = router.execute(ctx)
        assert result.category == "complaint"

    def test_adds_trace(self, router):
        ctx = AgentContext(ticket_id="T4", ticket_text="billing charge refund")
        result = router.execute(ctx)
        assert len(result.trace) >= 2  # start + complete
        assert result.trace[0]["agent"] == "RouterAgent"

    def test_status_set_to_success(self, router):
        ctx = AgentContext(ticket_id="T5", ticket_text="payment issue")
        router.execute(ctx)
        assert router.status == AgentStatus.SUCCESS


class TestRetrieverAgent:

    def test_retrieves_articles(self, retriever):
        ctx = AgentContext(
            ticket_id="T1",
            ticket_text="I was charged twice, need a refund",
            category="billing",
        )
        result = retriever.execute(ctx)
        assert len(result.retrieved_context) > 0

    def test_retrieval_metadata(self, retriever):
        ctx = AgentContext(
            ticket_id="T2",
            ticket_text="API 500 error",
            category="technical_support",
        )
        result = retriever.execute(ctx)
        assert "retrieval" in result.metadata
        assert result.metadata["retrieval"]["total_articles"] == 2


class TestReasoningAgent:

    def test_generates_response(self, reasoner):
        ctx = AgentContext(
            ticket_id="T1",
            ticket_text="Charged twice",
            category="billing",
            retrieved_context=[{"content": "Refunds processed in 5-7 days"}],
        )
        result = reasoner.execute(ctx)
        assert len(result.draft_response) > 0
        assert "billing" in result.draft_response.lower() or "refund" in result.draft_response.lower()

    def test_handles_empty_context(self, reasoner):
        ctx = AgentContext(
            ticket_id="T2",
            ticket_text="Some issue",
            category="technical_support",
            retrieved_context=[],
        )
        result = reasoner.execute(ctx)
        assert len(result.draft_response) > 0


class TestValidationAgent:

    def test_passes_good_response(self, validator):
        ctx = AgentContext(
            ticket_id="T1",
            ticket_text="billing charge issue",
            category="billing",
            confidence=0.9,
            draft_response="We apologize for the billing issue. Your refund has been processed.",
            retrieved_context=[{"content": "Refunds are processed within 5-7 business days."}],
        )
        result = validator.execute(ctx)
        assert "scores" in result.validation_result
        assert result.validation_result["overall_score"] > 0

    def test_detects_pii(self, validator):
        ctx = AgentContext(
            ticket_id="T2",
            ticket_text="test",
            category="billing",
            confidence=0.9,
            draft_response="Please send your SSN 123-45-6789 to verify.",
            retrieved_context=[],
        )
        result = validator.execute(ctx)
        assert any("PII" in issue for issue in result.validation_result.get("issues", []))


class TestToolInvocation:

    def test_tool_execution(self):
        registry = {"add": lambda a, b: a + b}
        tool = ToolInvocation("add", {"a": 1, "b": 2})
        result = tool.execute(registry)
        assert result == 3

    def test_tool_not_found(self):
        tool = ToolInvocation("missing_tool", {})
        with pytest.raises(ValueError, match="not found"):
            tool.execute({})
