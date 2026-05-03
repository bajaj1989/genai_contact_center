"""Tests for data simulation module."""

import json
import os
import pytest

from src.data_engineering.simulate_data import generate_all_data, _generate_ticket
from datetime import datetime


@pytest.fixture
def data_dir(tmp_path):
    """Generate test data in a temp directory."""
    paths = generate_all_data(n_tickets=50, n_customers=20, output_dir=str(tmp_path))
    return tmp_path, paths


class TestDataSimulation:

    def test_generates_ticket_files(self, data_dir):
        tmp_path, paths = data_dir
        assert os.path.exists(paths["tickets"])
        assert os.path.exists(paths["knowledge_base"])
        assert os.path.exists(paths["customers"])

    def test_ticket_count(self, data_dir):
        _, paths = data_dir
        with open(paths["tickets"]) as f:
            tickets = json.load(f)
        assert len(tickets) == 50

    def test_ticket_structure(self, data_dir):
        _, paths = data_dir
        with open(paths["tickets"]) as f:
            tickets = json.load(f)
        ticket = tickets[0]
        required_fields = [
            "ticket_id", "customer_id", "category", "body",
            "created_at", "status", "sentiment_score",
        ]
        for field in required_fields:
            assert field in ticket, f"Missing field: {field}"

    def test_ticket_categories_valid(self, data_dir):
        _, paths = data_dir
        valid = {"billing", "technical_support", "account_management",
                 "product_inquiry", "complaint"}
        with open(paths["tickets"]) as f:
            tickets = json.load(f)
        for t in tickets:
            assert t["category"] in valid

    def test_knowledge_base_loaded(self, data_dir):
        _, paths = data_dir
        with open(paths["knowledge_base"]) as f:
            kb = json.load(f)
        assert len(kb) >= 5
        assert all("content" in a for a in kb)

    def test_single_ticket_generation(self):
        ticket = _generate_ticket(1, datetime(2025, 1, 1))
        assert ticket["ticket_id"] == "TKT-000001"
        assert "body" in ticket
        assert len(ticket["body"]) > 0
