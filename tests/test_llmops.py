"""Tests for LLMOps module."""

import pytest

from src.llmops.prompt_manager import PromptManager, ResponseEvaluator
from src.llmops.monitoring import PipelineMonitor, FailureHandler


class TestPromptManager:

    def test_loads_prompts_from_disk(self):
        pm = PromptManager("config/prompts")
        prompts = pm.list_prompts()
        assert "router_prompt" in prompts
        assert "reasoning_prompt" in prompts

    def test_get_latest_prompt(self):
        pm = PromptManager("config/prompts")
        pv = pm.get_prompt("router_prompt", "latest")
        assert pv is not None
        assert "category" in pv.template.lower()

    def test_render_prompt(self):
        pm = PromptManager("config/prompts")
        rendered = pm.render("router_prompt", {"ticket_text": "I need a refund"})
        assert "I need a refund" in rendered

    def test_register_new_prompt(self):
        pm = PromptManager("config/prompts")
        pv = pm.register_prompt("test_prompt", "v2", "Hello {name}")
        assert pv.name == "test_prompt"
        assert pv.version == "v2"
        rendered = pm.render("test_prompt", {"name": "World"}, version="v2")
        assert rendered == "Hello World"

    def test_missing_prompt_returns_none(self):
        pm = PromptManager("config/prompts")
        assert pm.get_prompt("nonexistent") is None


class TestResponseEvaluator:

    def test_retrieval_evaluation(self):
        evaluator = ResponseEvaluator()
        results = evaluator.evaluate_retrieval(
            query="billing refund",
            retrieved_ids=["KB001", "KB002", "KB003"],
            relevant_ids=["KB001", "KB003"],
        )
        assert results["precision"].score > 0
        assert results["recall"].score > 0
        assert results["mrr"].score == 1.0  # KB001 is first and relevant

    def test_response_evaluation(self):
        evaluator = ResponseEvaluator()
        results = evaluator.evaluate_response(
            "Thank you for reaching out. We have processed your refund. "
            "It should appear in your account within 5-7 business days. "
            "Please let us know if you have any other questions.",
        )
        assert results["length"].score > 0
        assert results["readability"].score > 0


class TestPipelineMonitor:

    def test_run_lifecycle(self):
        monitor = PipelineMonitor(log_dir="data/test_monitoring")
        run = monitor.start_run("test-001")
        monitor.record_step("test-001", "step1", 100.5)
        monitor.record_step("test-001", "step2", 200.3)
        completed = monitor.end_run("test-001", "success")
        assert completed is not None
        assert completed.status == "success"
        assert len(completed.steps) == 2

    def test_cost_tracking(self):
        monitor = PipelineMonitor(log_dir="data/test_monitoring")
        monitor.track_cost("llm_call", 5)
        monitor.track_cost("embedding", 100)
        total = monitor.get_total_cost()
        assert total > 0

    def test_run_summary(self):
        monitor = PipelineMonitor(log_dir="data/test_monitoring")
        monitor.start_run("test-002")
        monitor.record_step("test-002", "ingest", 50.0)
        monitor.end_run("test-002")
        summary = monitor.get_run_summary("test-002")
        assert summary is not None
        assert summary["steps"] == 1


class TestFailureHandler:

    def test_handle_failure(self):
        handler = FailureHandler()
        entry = handler.handle_failure("ingestion", ValueError("bad data"))
        assert entry["severity"] == "medium"
        assert entry["error_type"] == "ValueError"

    def test_failure_summary(self):
        handler = FailureHandler()
        handler.handle_failure("step1", ValueError("err1"))
        handler.handle_failure("step2", ConnectionError("timeout"))
        summary = handler.get_failure_summary()
        assert summary["total_failures"] == 2
        assert summary["by_severity"]["high"] == 1
        assert summary["by_severity"]["medium"] == 1
