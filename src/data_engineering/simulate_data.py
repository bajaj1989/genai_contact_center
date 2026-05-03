"""
Track 3 - Data Simulation
Generates realistic customer support data for the entire pipeline.
"""

from __future__ import annotations

import json
import csv
import os
import random
import uuid
from datetime import datetime, timedelta
from typing import Any


CATEGORIES = ["billing", "technical_support", "account_management", "product_inquiry", "complaint"]

TICKET_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "I was charged twice for my subscription this month. Order #{order_id}. Please refund.",
        "Can you explain the charges on my latest invoice? I see an extra $49.99.",
        "I want to cancel my subscription and get a prorated refund for the remaining days.",
        "My payment method was declined but I have sufficient funds. Card ending {card_last4}.",
        "I upgraded my plan but was charged the old rate. Please adjust my billing.",
    ],
    "technical_support": [
        "The application crashes every time I try to export a PDF report.",
        "API endpoint /v2/users returns 500 error intermittently since yesterday.",
        "Dashboard loading time has increased from 2s to 15s after the latest update.",
        "Integration with Slack is broken — webhooks are not being delivered.",
        "Cannot upload files larger than 10MB even though my plan allows 100MB.",
    ],
    "account_management": [
        "I need to update the email address on my account from {old_email} to {new_email}.",
        "Please delete my account and all associated data per GDPR request.",
        "I'm locked out of my account after too many failed login attempts.",
        "How do I enable two-factor authentication on my account?",
        "I need to transfer account ownership to another team member.",
    ],
    "product_inquiry": [
        "What's the difference between the Pro and Enterprise plans?",
        "Does your platform support SSO with Azure Active Directory?",
        "Is there an API rate limit on the Business plan?",
        "Can I integrate your product with our on-premise Jira instance?",
        "Do you offer volume discounts for teams larger than 500 users?",
    ],
    "complaint": [
        "I've been waiting 5 days for a response to my previous ticket #{prev_ticket}. Unacceptable.",
        "Your service has been down 3 times this week. We're losing revenue because of this.",
        "The support agent gave me incorrect information that caused data loss.",
        "I was promised a feature 6 months ago and it's still not available.",
        "Your pricing increase of 40% with 2 weeks notice is unreasonable.",
    ],
}

KB_ARTICLES: list[dict[str, Any]] = [
    {
        "id": "KB001",
        "title": "Billing & Refund Policy",
        "category": "billing",
        "content": (
            "Refunds are processed within 5-7 business days. Duplicate charges are "
            "automatically detected and refunded. For subscription cancellations, prorated "
            "refunds are available within the first 30 days. Contact billing@company.com "
            "for invoice disputes. Payment method updates can be done in Settings > Billing."
        ),
    },
    {
        "id": "KB002",
        "title": "Troubleshooting PDF Export",
        "category": "technical_support",
        "content": (
            "PDF export issues are commonly caused by: 1) Browser cache - clear cache and retry, "
            "2) Large datasets - try exporting in smaller batches, 3) Special characters in "
            "report names - use alphanumeric names only. If the issue persists, check the browser "
            "console for errors and contact support with the error details."
        ),
    },
    {
        "id": "KB003",
        "title": "API Error Codes Reference",
        "category": "technical_support",
        "content": (
            "500 errors indicate server-side issues. Check status.company.com for ongoing "
            "incidents. For intermittent 500s: 1) Verify request payload format, 2) Check "
            "rate limits (100 req/min for Pro, 1000 for Enterprise), 3) Ensure API version "
            "compatibility. Report persistent 500s with request ID from response headers."
        ),
    },
    {
        "id": "KB004",
        "title": "Account Security & Access",
        "category": "account_management",
        "content": (
            "Account lockouts reset after 30 minutes. For immediate unlock, verify identity "
            "via email OTP. Two-factor authentication: Settings > Security > Enable 2FA. "
            "Supported methods: authenticator app, SMS, hardware key. Account deletion "
            "requests are processed within 30 days per GDPR/CCPA requirements."
        ),
    },
    {
        "id": "KB005",
        "title": "Plan Comparison Guide",
        "category": "product_inquiry",
        "content": (
            "Pro Plan ($49/user/mo): 50GB storage, API access, email support, 100 req/min. "
            "Enterprise Plan ($99/user/mo): Unlimited storage, priority API, 24/7 support, "
            "1000 req/min, SSO, audit logs, custom integrations. Volume discounts: 10% for "
            "100+ users, 20% for 500+ users. All plans include Slack and Jira integration."
        ),
    },
    {
        "id": "KB006",
        "title": "Escalation & SLA Policy",
        "category": "complaint",
        "content": (
            "Response SLAs: Critical - 1 hour, High - 4 hours, Medium - 24 hours, Low - 48 "
            "hours. Escalation path: L1 Support > L2 Engineering > Engineering Manager > VP. "
            "SLA breaches trigger automatic escalation. Compensation for downtime: service "
            "credits at 10x the downtime duration applied to next billing cycle."
        ),
    },
]

PRIORITIES = ["critical", "high", "medium", "low"]
CHANNELS = ["email", "chat", "phone", "web_form", "api"]
SENTIMENTS = ["positive", "neutral", "negative", "very_negative"]


def _generate_ticket(ticket_id: int, base_date: datetime) -> dict[str, Any]:
    """Generate a single simulated support ticket."""
    category = random.choice(CATEGORIES)
    template = random.choice(TICKET_TEMPLATES[category])

    text = template.format(
        order_id=random.randint(100000, 999999),
        card_last4=random.randint(1000, 9999),
        old_email=f"user{random.randint(1, 999)}@old.com",
        new_email=f"user{random.randint(1, 999)}@new.com",
        prev_ticket=f"TKT-{random.randint(10000, 99999)}",
    )

    created_at = base_date + timedelta(
        hours=random.randint(0, 720),
        minutes=random.randint(0, 59),
    )

    # Simulate some data quality issues (nulls, outliers) for GE to catch
    priority = random.choice(PRIORITIES)
    if random.random() < 0.03:  # 3% null priority
        priority = None

    customer_id = f"CUST-{random.randint(1000, 9999)}"
    if random.random() < 0.02:  # 2% invalid customer ID
        customer_id = ""

    sentiment_score = round(random.uniform(-1.0, 1.0), 3)
    if random.random() < 0.01:  # 1% outlier scores
        sentiment_score = round(random.uniform(5.0, 10.0), 3)

    return {
        "ticket_id": f"TKT-{ticket_id:06d}",
        "customer_id": customer_id,
        "category": category,
        "priority": priority,
        "channel": random.choice(CHANNELS),
        "subject": text[:80],
        "body": text,
        "sentiment_score": sentiment_score,
        "created_at": created_at.isoformat(),
        "updated_at": (created_at + timedelta(minutes=random.randint(5, 1440))).isoformat(),
        "status": random.choice(["open", "in_progress", "resolved", "closed"]),
        "assigned_to": f"agent_{random.randint(1, 20):03d}" if random.random() > 0.15 else None,
        "resolution_time_minutes": random.randint(10, 4320) if random.random() > 0.3 else None,
        "tags": random.sample(
            ["urgent", "vip", "recurring", "first_contact", "escalated", "automated"],
            k=random.randint(0, 3),
        ),
    }


def _generate_customers(n: int = 500) -> list[dict[str, Any]]:
    """Generate simulated customer records."""
    plans = ["free", "pro", "enterprise"]
    regions = ["us-east", "us-west", "eu-west", "eu-central", "ap-southeast"]
    customers = []
    for i in range(n):
        signup = datetime(2023, 1, 1) + timedelta(days=random.randint(0, 730))
        customers.append({
            "customer_id": f"CUST-{1000 + i}",
            "name": f"Customer {1000 + i}",
            "email": f"customer{1000 + i}@example.com",
            "plan": random.choice(plans),
            "region": random.choice(regions),
            "signup_date": signup.strftime("%Y-%m-%d"),
            "monthly_spend": round(random.uniform(0, 500), 2),
            "ticket_count": random.randint(0, 50),
            "is_active": random.random() > 0.1,
        })
    return customers


def generate_all_data(
    n_tickets: int = 2000,
    n_customers: int = 500,
    output_dir: str = "data/raw",
) -> dict[str, str]:
    """Generate all simulated datasets and write to disk."""
    os.makedirs(output_dir, exist_ok=True)

    # --- Tickets (JSON) ---
    base_date = datetime(2025, 1, 1)
    tickets = [_generate_ticket(i, base_date) for i in range(1, n_tickets + 1)]
    tickets_path = os.path.join(output_dir, "tickets.json")
    with open(tickets_path, "w") as f:
        json.dump(tickets, f, indent=2)

    # --- Knowledge Base (JSON) ---
    kb_path = os.path.join(output_dir, "knowledge_base.json")
    with open(kb_path, "w") as f:
        json.dump(KB_ARTICLES, f, indent=2)

    # --- Customers (CSV) ---
    customers = _generate_customers(n_customers)
    customers_path = os.path.join(output_dir, "customers.csv")
    with open(customers_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=customers[0].keys())
        writer.writeheader()
        writer.writerows(customers)

    paths = {
        "tickets": tickets_path,
        "knowledge_base": kb_path,
        "customers": customers_path,
    }
    print(f"Generated {n_tickets} tickets -> {tickets_path}")
    print(f"Generated {len(KB_ARTICLES)} KB articles -> {kb_path}")
    print(f"Generated {n_customers} customers -> {customers_path}")
    return paths


if __name__ == "__main__":
    generate_all_data()
