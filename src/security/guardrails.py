"""
Track 6 - Security & Governance
Prompt injection detection, PII redaction, RBAC, and audit logging.
"""

from __future__ import annotations

import re
import json
import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class ThreatLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class GuardrailResult:
    safe: bool
    threat_level: ThreatLevel = ThreatLevel.NONE
    reason: str = ""
    details: list[str] = field(default_factory=list)


class GuardrailsEngine:
    """
    Comprehensive guardrails for AI safety:
    - Prompt injection detection
    - PII redaction
    - Output safety checks
    - Audit logging
    """

    # Prompt injection patterns
    INJECTION_PATTERNS = [
        r'ignore\s+(all\s+)?previous\s+instructions',
        r'you\s+are\s+now\s+a',
        r'system\s*prompt',
        r'forget\s+(everything|all|your)',
        r'override\s+(your|the)\s+(instructions|rules)',
        r'pretend\s+you\s+are',
        r'act\s+as\s+if',
        r'disregard\s+(all|your|the)',
        r'new\s+instructions?\s*:',
        r'<\s*/?script',
        r'javascript\s*:',
    ]

    # PII patterns for redaction
    PII_PATTERNS = {
        "email": (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', "[EMAIL_REDACTED]"),
        "phone": (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', "[PHONE_REDACTED]"),
        "ssn": (r'\b\d{3}-\d{2}-\d{4}\b', "[SSN_REDACTED]"),
        "credit_card": (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', "[CC_REDACTED]"),
    }

    # Data exfiltration patterns
    EXFILTRATION_PATTERNS = [
        r'send\s+(this|the|all)\s+(data|information|content)\s+to',
        r'forward\s+to\s+\S+@\S+',
        r'upload\s+to\s+https?://',
        r'curl\s+.*\s+https?://',
    ]

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.audit_log_path = "data/audit"
        os.makedirs(self.audit_log_path, exist_ok=True)

    def check_input(self, text: str) -> dict[str, Any]:
        """Check input text for prompt injection and other threats."""
        issues = []

        # Length check
        max_len = self.config.get("max_input_length", 5000)
        if len(text) > max_len:
            issues.append(f"Input exceeds max length ({len(text)} > {max_len})")

        # Prompt injection detection
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                issues.append(f"Prompt injection detected: pattern '{pattern}'")

        # Data exfiltration detection
        for pattern in self.EXFILTRATION_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                issues.append(f"Potential data exfiltration: pattern '{pattern}'")

        # Custom blocked patterns from config
        for blocked in self.config.get("blocked_patterns", []):
            if blocked.lower() in text.lower():
                issues.append(f"Blocked pattern detected: '{blocked}'")

        safe = len(issues) == 0
        threat_level = (
            ThreatLevel.NONE if safe
            else ThreatLevel.CRITICAL if any("injection" in i for i in issues)
            else ThreatLevel.HIGH if any("exfiltration" in i for i in issues)
            else ThreatLevel.MEDIUM
        )

        result = {
            "safe": safe,
            "threat_level": threat_level.value,
            "reason": "; ".join(issues) if issues else "",
            "issues": issues,
        }

        self._audit_log("input_check", result)
        return result

    def check_output(self, text: str) -> dict[str, Any]:
        """Check output text for PII leakage and safety issues."""
        issues = []
        pii_found = {}

        for pii_type, (pattern, _) in self.PII_PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                pii_found[pii_type] = len(matches)
                issues.append(f"PII found in output: {pii_type} ({len(matches)} instances)")

        safe = len(issues) == 0
        result = {
            "safe": safe,
            "pii_found": pii_found,
            "issues": issues,
            "reason": "; ".join(issues) if issues else "",
        }

        self._audit_log("output_check", result)
        return result

    def redact_pii(self, text: str) -> tuple[str, dict[str, int]]:
        """Redact PII from text and return redacted text + counts."""
        redacted = text
        counts: dict[str, int] = {}

        for pii_type, (pattern, replacement) in self.PII_PATTERNS.items():
            matches = re.findall(pattern, redacted)
            if matches:
                counts[pii_type] = len(matches)
                redacted = re.sub(pattern, replacement, redacted)

        return redacted, counts

    def _audit_log(self, event_type: str, data: dict[str, Any]) -> None:
        """Write an audit log entry."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "data": data,
        }
        log_file = os.path.join(
            self.audit_log_path,
            f"audit_{datetime.now().strftime('%Y%m%d')}.jsonl",
        )
        with open(log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")


# ── Role-Based Access Control ───────────────────────────────────────

@dataclass
class Role:
    name: str
    permissions: set[str]


class RBACManager:
    """Simple RBAC implementation for AI platform access control."""

    ROLES = {
        "admin": Role("admin", {
            "read_tickets", "write_tickets", "manage_agents",
            "view_audit_logs", "manage_users", "configure_guardrails",
            "access_gold_data", "access_silver_data", "access_bronze_data",
        }),
        "analyst": Role("analyst", {
            "read_tickets", "access_gold_data", "access_silver_data",
            "view_audit_logs",
        }),
        "agent": Role("agent", {
            "read_tickets", "write_tickets", "access_gold_data",
        }),
        "viewer": Role("viewer", {
            "read_tickets", "access_gold_data",
        }),
    }

    def __init__(self):
        self._user_roles: dict[str, str] = {}

    def assign_role(self, user_id: str, role_name: str) -> bool:
        if role_name not in self.ROLES:
            return False
        self._user_roles[user_id] = role_name
        return True

    def check_permission(self, user_id: str, permission: str) -> bool:
        role_name = self._user_roles.get(user_id)
        if not role_name:
            return False
        role = self.ROLES.get(role_name)
        if not role:
            return False
        return permission in role.permissions

    def get_user_permissions(self, user_id: str) -> set[str]:
        role_name = self._user_roles.get(user_id)
        if not role_name:
            return set()
        role = self.ROLES.get(role_name)
        return role.permissions if role else set()
