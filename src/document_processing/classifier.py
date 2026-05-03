"""
Track 4 - Intelligent Document Processing
Ticket classification and entity extraction pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class ExtractionResult:
    """Result of entity extraction from a document."""
    entities: dict[str, list[str]] = field(default_factory=dict)
    confidence: float = 0.0
    confidence_level: ConfidenceLevel = ConfidenceLevel.LOW
    raw_text: str = ""
    exceptions: list[str] = field(default_factory=list)


class TicketClassifier:
    """Classifies and extracts entities from support tickets."""

    # Entity extraction patterns
    ENTITY_PATTERNS = {
        "order_id": r'(?:order|#)\s*#?(\d{5,8})',
        "ticket_ref": r'(TKT-\d{4,6})',
        "email": r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})',
        "card_last4": r'(?:card|ending)\s+(\d{4})',
        "error_code": r'(?:error|code)\s+(\d{3,4})',
        "api_endpoint": r'(/v\d+/\w+(?:/\w+)*)',
        "amount": r'\$(\d+(?:\.\d{2})?)',
        "time_reference": r'(\d+)\s*(?:days?|hours?|minutes?|weeks?)',
    }

    URGENCY_INDICATORS = {
        "critical": ["urgent", "emergency", "asap", "immediately", "critical", "down"],
        "high": ["important", "soon", "quickly", "broken", "cannot", "blocked"],
        "medium": ["when possible", "would like", "please", "help"],
        "low": ["question", "wondering", "curious", "information"],
    }

    def extract_entities(self, text: str) -> ExtractionResult:
        """Extract structured entities from ticket text."""
        entities: dict[str, list[str]] = {}
        exceptions: list[str] = []

        for entity_type, pattern in self.ENTITY_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = list(set(matches))

        # Compute extraction confidence
        total_patterns = len(self.ENTITY_PATTERNS)
        matched_patterns = len(entities)
        confidence = matched_patterns / total_patterns if total_patterns else 0.0

        # Flag low-confidence extractions
        if confidence < 0.2:
            exceptions.append("Low entity extraction confidence - manual review recommended")

        confidence_level = (
            ConfidenceLevel.HIGH if confidence >= 0.4
            else ConfidenceLevel.MEDIUM if confidence >= 0.2
            else ConfidenceLevel.LOW
        )

        return ExtractionResult(
            entities=entities,
            confidence=round(confidence, 3),
            confidence_level=confidence_level,
            raw_text=text,
            exceptions=exceptions,
        )

    def assess_urgency(self, text: str) -> dict[str, Any]:
        """Assess ticket urgency based on language indicators."""
        text_lower = text.lower()
        scores: dict[str, int] = {}

        for level, keywords in self.URGENCY_INDICATORS.items():
            scores[level] = sum(1 for kw in keywords if kw in text_lower)

        # Pick highest scoring level
        if not any(scores.values()):
            return {"urgency": "medium", "confidence": 0.3, "scores": scores}

        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        total_matches = sum(scores.values())
        confidence = scores[best] / total_matches if total_matches else 0.0

        return {
            "urgency": best,
            "confidence": round(confidence, 3),
            "scores": scores,
        }

    def process_ticket(self, ticket_id: str, text: str) -> dict[str, Any]:
        """Full document processing pipeline for a single ticket."""
        extraction = self.extract_entities(text)
        urgency = self.assess_urgency(text)

        return {
            "ticket_id": ticket_id,
            "entities": extraction.entities,
            "extraction_confidence": extraction.confidence,
            "confidence_level": extraction.confidence_level.value,
            "urgency": urgency["urgency"],
            "urgency_confidence": urgency["confidence"],
            "exceptions": extraction.exceptions,
            "needs_manual_review": extraction.confidence_level == ConfidenceLevel.LOW,
        }
