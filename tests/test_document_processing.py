"""Tests for intelligent document processing."""

import pytest

from src.document_processing.classifier import TicketClassifier, ConfidenceLevel


@pytest.fixture
def classifier():
    return TicketClassifier()


class TestEntityExtraction:

    def test_extracts_order_id(self, classifier):
        result = classifier.extract_entities("My order #123456 has a problem")
        assert "order_id" in result.entities
        assert "123456" in result.entities["order_id"]

    def test_extracts_email(self, classifier):
        result = classifier.extract_entities("Contact me at user@example.com")
        assert "email" in result.entities

    def test_extracts_ticket_ref(self, classifier):
        result = classifier.extract_entities("Regarding TKT-12345")
        assert "ticket_ref" in result.entities

    def test_extracts_amount(self, classifier):
        result = classifier.extract_entities("I was charged $49.99 extra")
        assert "amount" in result.entities
        assert "49.99" in result.entities["amount"]

    def test_extracts_api_endpoint(self, classifier):
        result = classifier.extract_entities("The endpoint /v2/users returns 500")
        assert "api_endpoint" in result.entities

    def test_low_confidence_flagged(self, classifier):
        result = classifier.extract_entities("Hello, I need help.")
        assert result.confidence_level == ConfidenceLevel.LOW
        assert len(result.exceptions) > 0


class TestUrgencyAssessment:

    def test_critical_urgency(self, classifier):
        result = classifier.assess_urgency("This is urgent! System is down!")
        assert result["urgency"] == "critical"

    def test_high_urgency(self, classifier):
        result = classifier.assess_urgency("This is important, I cannot access my account")
        assert result["urgency"] == "high"

    def test_low_urgency(self, classifier):
        result = classifier.assess_urgency("I have a question about your product")
        assert result["urgency"] == "low"


class TestFullPipeline:

    def test_process_ticket(self, classifier):
        result = classifier.process_ticket(
            "TKT-001",
            "Urgent! Order #123456 was charged $99.99 twice. Contact me at user@test.com",
        )
        assert result["ticket_id"] == "TKT-001"
        assert result["urgency"] == "critical"
        assert "order_id" in result["entities"]
        assert "email" in result["entities"]
        assert "amount" in result["entities"]
