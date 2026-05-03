"""
Track 1 - Reasoning Agent
Generates draft responses using retrieved context.
"""

from __future__ import annotations

from typing import Any

from src.agents.base import BaseAgent, AgentContext, AgentStatus


# Response templates by category (simulates LLM generation)
RESPONSE_TEMPLATES: dict[str, str] = {
    "billing": (
        "Thank you for reaching out about your billing concern. "
        "Based on our records and policies: {context_summary}\n\n"
        "Next steps:\n"
        "1. We've flagged your account for review by our billing team.\n"
        "2. {action_item}\n"
        "3. You should see the resolution reflected within 5-7 business days.\n\n"
        "If you have any further questions, please don't hesitate to reach out."
    ),
    "technical_support": (
        "I understand you're experiencing a technical issue. "
        "Here's what we've found: {context_summary}\n\n"
        "Recommended troubleshooting steps:\n"
        "1. {action_item}\n"
        "2. Clear your browser cache and retry the operation.\n"
        "3. If the issue persists, please share any error messages or "
        "screenshots so we can investigate further.\n\n"
        "Our engineering team is monitoring this and will provide updates."
    ),
    "account_management": (
        "I'd be happy to help with your account request. "
        "{context_summary}\n\n"
        "To proceed:\n"
        "1. {action_item}\n"
        "2. For security, we may need to verify your identity.\n"
        "3. Changes typically take effect within 24 hours.\n\n"
        "Please let us know if you need anything else."
    ),
    "product_inquiry": (
        "Great question! Here's the information you requested: "
        "{context_summary}\n\n"
        "Key details:\n"
        "- {action_item}\n"
        "- Our team is available for a detailed walkthrough if needed.\n\n"
        "Would you like to schedule a demo or discuss further?"
    ),
    "complaint": (
        "I sincerely apologize for the inconvenience you've experienced. "
        "We take your feedback seriously. {context_summary}\n\n"
        "Immediate actions:\n"
        "1. {action_item}\n"
        "2. Your case has been escalated to our management team.\n"
        "3. We'll follow up within 24 hours with a resolution.\n\n"
        "Thank you for your patience, and again, we're sorry for the trouble."
    ),
}


class ReasoningAgent(BaseAgent):
    """Generates draft responses grounded in retrieved context."""

    def __init__(self, config: dict):
        super().__init__("ReasoningAgent", config)
        self.max_tokens = config.get("max_tokens", 512)

    def execute(self, context: AgentContext) -> AgentContext:
        self.status = AgentStatus.RUNNING
        self._log(f"Generating response for ticket: {context.ticket_id}")
        context.add_trace(self.name, "generation_start")

        try:
            # Build context summary from retrieved articles
            context_summary = self._build_context_summary(context.retrieved_context)
            action_item = self._extract_action_item(context)

            # Select template and fill
            template = RESPONSE_TEMPLATES.get(
                context.category,
                RESPONSE_TEMPLATES["technical_support"],
            )
            draft = template.format(
                context_summary=context_summary,
                action_item=action_item,
            )

            # Truncate if needed
            if len(draft) > self.max_tokens * 4:  # rough char estimate
                draft = draft[:self.max_tokens * 4] + "..."

            context.draft_response = draft
            context.metadata["generation"] = {
                "template_used": context.category,
                "context_articles_used": len(context.retrieved_context),
                "response_length": len(draft),
            }

            self.status = AgentStatus.SUCCESS
            context.add_trace(self.name, "generation_complete", {
                "response_length": len(draft),
            })
            self._log(f"Generated response ({len(draft)} chars)")

        except Exception as e:
            self.status = AgentStatus.FAILED
            context.add_trace(self.name, "generation_error", str(e))
            self._log(f"Generation failed: {e}")
            raise

        return context

    def _build_context_summary(self, articles: list[dict[str, Any]]) -> str:
        """Summarize retrieved articles into a coherent context block."""
        if not articles:
            return "We're looking into this matter and will provide more details shortly."

        summaries = []
        for article in articles[:3]:  # Use top 3
            summaries.append(article.get("content", "")[:200])

        return " ".join(summaries)

    def _extract_action_item(self, context: AgentContext) -> str:
        """Extract the most relevant action item from context."""
        action_map = {
            "billing": "We'll process your billing adjustment and send a confirmation email.",
            "technical_support": "Check our status page at status.company.com for any ongoing incidents.",
            "account_management": "Navigate to Settings > Account to manage your preferences.",
            "product_inquiry": "Visit our comparison page for detailed plan features.",
            "complaint": "A senior support manager will personally handle your case.",
        }
        return action_map.get(context.category, "Our team will review and respond promptly.")
