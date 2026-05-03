"""
Track 1 - Router Agent
Classifies ticket intent and routes to the appropriate handler.
"""

from __future__ import annotations

import re
import random
from typing import Any

from src.agents.base import BaseAgent, AgentContext, AgentStatus


# Keyword-based classification (simulates LLM classification)
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "billing": [
        "charge", "invoice", "refund", "payment", "subscription",
        "billing", "price", "cost", "fee", "credit card", "declined",
    ],
    "technical_support": [
        "error", "bug", "crash", "slow", "broken", "api", "500",
        "performance", "loading", "integration", "webhook", "upload",
    ],
    "account_management": [
        "login", "password", "account", "email", "locked", "2fa",
        "delete", "profile", "access", "authentication", "transfer",
    ],
    "product_inquiry": [
        "plan", "feature", "pricing", "compare", "support", "sso",
        "enterprise", "pro", "limit", "rate", "discount", "volume",
    ],
    "complaint": [
        "waiting", "unacceptable", "terrible", "worst", "escalat",
        "frustrated", "disappointed", "promised", "unreasonable", "down",
    ],
}


class RouterAgent(BaseAgent):
    """Classifies tickets and routes them to the correct processing path."""

    def __init__(self, config: dict):
        super().__init__("RouterAgent", config)
        self.categories = config.get("categories", list(CATEGORY_KEYWORDS.keys()))

    def execute(self, context: AgentContext) -> AgentContext:
        self.status = AgentStatus.RUNNING
        self._log(f"Classifying ticket: {context.ticket_id}")
        context.add_trace(self.name, "classify_start")

        try:
            classification = self._classify(context.ticket_text)
            context.category = classification["category"]
            context.confidence = classification["confidence"]
            context.metadata["routing"] = classification

            self.status = AgentStatus.SUCCESS
            context.add_trace(self.name, "classify_complete", classification)
            self._log(
                f"Classified as '{classification['category']}' "
                f"(confidence: {classification['confidence']:.2f})"
            )
        except Exception as e:
            self.status = AgentStatus.FAILED
            context.add_trace(self.name, "classify_error", str(e))
            self._log(f"Classification failed: {e}")
            raise

        return context

    def _classify(self, text: str) -> dict[str, Any]:
        """
        Classify ticket text using keyword matching.
        In production, this would call an LLM with the router prompt.
        """
        text_lower = text.lower()
        scores: dict[str, float] = {}

        for category, keywords in CATEGORY_KEYWORDS.items():
            if category not in self.categories:
                continue
            match_count = sum(1 for kw in keywords if kw in text_lower)
            # Normalize by keyword list length
            scores[category] = match_count / len(keywords) if keywords else 0.0

        if not scores or max(scores.values()) == 0:
            # Default fallback
            best_category = "technical_support"
            confidence = 0.3
        else:
            best_category = max(scores, key=scores.get)  # type: ignore[arg-type]
            confidence = min(scores[best_category] * 3.0, 0.99)  # Scale up
            # Add slight randomness to simulate LLM variability
            confidence = round(confidence + random.uniform(-0.05, 0.05), 3)
            confidence = max(0.1, min(confidence, 0.99))

        return {
            "category": best_category,
            "confidence": confidence,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "reasoning": f"Matched keywords for '{best_category}' with highest score",
        }
