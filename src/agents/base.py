"""
Track 1 - Base Agent Framework
Defines the agent interface, state management, and context propagation.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"


@dataclass
class AgentContext:
    """Propagated context across the agent pipeline."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    ticket_id: str = ""
    ticket_text: str = ""
    category: str = ""
    confidence: float = 0.0
    retrieved_context: list[dict[str, Any]] = field(default_factory=list)
    draft_response: str = ""
    validation_result: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def add_trace(self, agent_name: str, action: str, details: Any = None) -> None:
        self.trace.append({
            "agent": agent_name,
            "action": action,
            "details": details,
            "timestamp": datetime.now().isoformat(),
        })


class BaseAgent(ABC):
    """Abstract base class for all agents in the pipeline."""

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self.status = AgentStatus.IDLE

    @abstractmethod
    def execute(self, context: AgentContext) -> AgentContext:
        """Execute the agent's task and return updated context."""
        ...

    def _log(self, message: str) -> None:
        print(f"[{self.name}] {message}")


class ToolInvocation:
    """Represents a tool call made by an agent (MCP / A2A pattern)."""

    def __init__(self, tool_name: str, parameters: dict[str, Any]):
        self.tool_name = tool_name
        self.parameters = parameters
        self.invocation_id = str(uuid.uuid4())
        self.result: Any = None
        self.error: str | None = None
        self.timestamp = datetime.now().isoformat()

    def execute(self, tool_registry: dict) -> Any:
        """Execute the tool from a registry of available tools."""
        if self.tool_name not in tool_registry:
            self.error = f"Tool '{self.tool_name}' not found in registry"
            raise ValueError(self.error)
        try:
            self.result = tool_registry[self.tool_name](**self.parameters)
            return self.result
        except Exception as e:
            self.error = str(e)
            raise

    def to_dict(self) -> dict:
        return {
            "invocation_id": self.invocation_id,
            "tool_name": self.tool_name,
            "parameters": self.parameters,
            "result": str(self.result)[:200] if self.result else None,
            "error": self.error,
            "timestamp": self.timestamp,
        }
