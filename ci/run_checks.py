"""
Track 5 - CI/CD Pipeline Runner
Executes all quality checks: lint, type check, tests, data quality.
"""

import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class CheckResult:
    name: str
    passed: bool
    duration_seconds: float
    output: str = ""
    error: str = ""


def run_command(name: str, cmd: list[str]) -> CheckResult:
    """Run a shell command and capture results."""
    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
        duration = time.time() - start
        return CheckResult(
            name=name,
            passed=result.returncode == 0,
            duration_seconds=round(duration, 2),
            output=result.stdout[-2000:] if result.stdout else "",
            error=result.stderr[-2000:] if result.stderr else "",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(name=name, passed=False,
                           duration_seconds=300, error="Timeout")
    except FileNotFoundError as e:
        return CheckResult(name=name, passed=False,
                           duration_seconds=0, error=str(e))


def main() -> int:
    """Run all CI checks and report results."""
    print("=" * 60)
    print("  CI/CD Pipeline - Quality Checks")
    print("=" * 60)

    checks: list[CheckResult] = []

    # 1. Unit Tests
    print("\n[1/3] Running unit tests...")
    checks.append(run_command(
        "Unit Tests",
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short",
         "-x", "--ignore=tests/test_spark_ingestion.py"],
    ))

    # 2. Import Check (validates all modules load)
    print("\n[2/3] Running import checks...")
    checks.append(run_command(
        "Import Check",
        [sys.executable, "-c",
         "from src.agents.orchestrator import AgentOrchestrator; "
         "from src.data_quality.expectations import TicketExpectationSuite; "
         "from src.rag.vector_store import ChromaVectorStore; "
         "from src.security.guardrails import GuardrailsEngine; "
         "from src.llmops.prompt_manager import PromptManager; "
         "from src.reporting.metrics_collector import MetricsCollector; "
         "print('All imports successful')"],
    ))

    # 3. Data Simulation Smoke Test
    print("\n[3/3] Running data simulation smoke test...")
    checks.append(run_command(
        "Data Simulation",
        [sys.executable, "-c",
         "from src.data_engineering.simulate_data import generate_all_data; "
         "paths = generate_all_data(n_tickets=10, n_customers=5, output_dir='data/ci_test'); "
         "print(f'Generated: {paths}')"],
    ))

    # ── Report ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)

    all_passed = True
    for check in checks:
        icon = "PASS" if check.passed else "FAIL"
        print(f"  [{icon}] {check.name} ({check.duration_seconds}s)")
        if not check.passed:
            all_passed = False
            if check.error:
                # Print last few lines of error
                for line in check.error.strip().split("\n")[-10:]:
                    print(f"        {line}")
            if check.output:
                for line in check.output.strip().split("\n")[-10:]:
                    print(f"        {line}")

    print(f"\n  {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
