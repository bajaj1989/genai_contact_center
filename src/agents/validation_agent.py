"""
Track 1 - Validation Agent
Validates response quality, safety, and accuracy.
"""

from __future__ import annotations

import re
from typing import Any

from src.agents.base import BaseAgent, AgentContext, AgentStatus


# PII patterns to detect
PII_PATTERNS = {
    "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
    "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
    "credit_card": r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
}

# Toxic / harmful content indicators
TOXIC_PATTERNS = [
    r'\b(stupid|idiot|dumb|hate)\b',
    r'\b(kill|die|threat)\b',
]


class ValidationAgent(BaseAgent):
    """Validates draft responses for quality, safety, and accuracy."""

    def __init__(self, config: dict):
        super().__init__("ValidationAgent", config)
        self.confidence_threshold = config.get("confidence_threshold", 0.7)
        self.checks = config.get("checks", [
            "relevance_score", "hallucination_check",
            "toxicity_check", "pii_check", "confidence_threshold",
        ])

    def execute(self, context: AgentContext) -> AgentContext:
        self.status = AgentStatus.RUNNING
        self._log(f"Validating response for ticket: {context.ticket_id}")
        context.add_trace(self.name, "validation_start")

        try:
            scores = {}
            issues = []

            # Run each configured check
            if "relevance_score" in self.checks:
                scores["relevance"] = self._check_relevance(context)

            if "hallucination_check" in self.checks:
                scores["accuracy"] = self._check_hallucination(context)

            if "toxicity_check" in self.checks:
                score, toxic_issues = self._check_toxicity(context.draft_response)
                scores["safety"] = score
                issues.extend(toxic_issues)

            if "pii_check" in self.checks:
                score, pii_issues = self._check_pii(context.draft_response)
                scores["pii_safety"] = score
                issues.extend(pii_issues)

            if "confidence_threshold" in self.checks:
                scores["confidence"] = (
                    1.0 if context.confidence >= self.confidence_threshold else 0.5
                )

            # Compute overall score
            overall = sum(scores.values()) / len(scores) if scores else 0.0
            passed = overall >= self.confidence_threshold and len(issues) == 0

            validation_result = {
                "scores": {k: round(v, 3) for k, v in scores.items()},
                "overall_score": round(overall, 3),
                "passed": passed,
                "issues": issues,
                "feedback": self._generate_feedback(scores, issues),
            }

            context.validation_result = validation_result
            context.metadata["validation"] = validation_result

            if passed:
                self.status = AgentStatus.SUCCESS
                self._log(f"Validation PASSED (score: {overall:.2f})")
            else:
                self.status = AgentStatus.NEEDS_REVIEW
                self._log(f"Validation NEEDS REVIEW (score: {overall:.2f}, issues: {issues})")

            context.add_trace(self.name, "validation_complete", validation_result)

        except Exception as e:
            self.status = AgentStatus.FAILED
            context.add_trace(self.name, "validation_error", str(e))
            self._log(f"Validation failed: {e}")
            raise

        return context

    def _check_relevance(self, context: AgentContext) -> float:
        """Check if the response is relevant to the ticket category."""
        response_lower = context.draft_response.lower()
        category_terms = {
            "billing": ["billing", "charge", "refund", "payment", "invoice"],
            "technical_support": ["error", "issue", "troubleshoot", "fix", "technical"],
            "account_management": ["account", "settings", "profile", "security"],
            "product_inquiry": ["plan", "feature", "pricing", "enterprise"],
            "complaint": ["apologize", "sorry", "escalat", "resolve", "feedback"],
        }
        terms = category_terms.get(context.category, [])
        if not terms:
            return 0.7
        matches = sum(1 for t in terms if t in response_lower)
        return min(matches / max(len(terms) * 0.5, 1), 1.0)

    def _check_hallucination(self, context: AgentContext) -> float:
        """
        Check if the response is grounded in the retrieved context.
        Simulates a hallucination detection model.
        """
        if not context.retrieved_context:
            return 0.5  # No context to ground against

        response_words = set(context.draft_response.lower().split())
        context_words = set()
        for article in context.retrieved_context:
            context_words.update(article.get("content", "").lower().split())

        # What fraction of response words appear in context?
        if not response_words:
            return 1.0
        grounded = len(response_words & context_words) / len(response_words)
        return min(grounded * 2.0, 1.0)  # Scale up since templates add words

    def _check_toxicity(self, text: str) -> tuple[float, list[str]]:
        """Check for toxic or harmful content."""
        issues = []
        for pattern in TOXIC_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                issues.append(f"Potential toxic content: {matches}")
        score = 1.0 if not issues else 0.3
        return score, issues

    def _check_pii(self, text: str) -> tuple[float, list[str]]:
        """Check for PII leakage in the response."""
        issues = []
        for pii_type, pattern in PII_PATTERNS.items():
            if re.search(pattern, text):
                issues.append(f"PII detected: {pii_type}")
        score = 1.0 if not issues else 0.2
        return score, issues

    def _generate_feedback(
        self, scores: dict[str, float], issues: list[str],
    ) -> str:
        """Generate human-readable feedback."""
        feedback_parts = []
        for metric, score in scores.items():
            if score < 0.7:
                feedback_parts.append(f"Low {metric} score ({score:.2f})")
        feedback_parts.extend(issues)
        return "; ".join(feedback_parts) if feedback_parts else "Response meets quality standards."
