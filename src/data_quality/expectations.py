"""
Track 3/5 - Data Quality with Great Expectations
Defines expectation suites for each layer of the lakehouse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExpectationResult:
    """Result of a single expectation check."""
    expectation: str
    column: str | None
    success: bool
    observed_value: Any
    details: str = ""


@dataclass
class SuiteResult:
    """Result of running a full expectation suite."""
    suite_name: str
    success: bool
    total_expectations: int = 0
    passed: int = 0
    failed: int = 0
    results: list[ExpectationResult] = field(default_factory=list)
    run_timestamp: str = ""

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total_expectations if self.total_expectations else 0.0


class TicketExpectationSuite:
    """
    Great Expectations-style validation suite for support tickets.
    Implements checks at Bronze and Silver layers.
    """

    def __init__(self, suite_name: str = "ticket_quality_suite"):
        self.suite_name = suite_name
        self._expectations: list[dict] = []
        self._build_expectations()

    def _build_expectations(self) -> None:
        """Define all expectations for the ticket dataset."""
        # ── Column presence ──
        self._expectations.append({
            "type": "expect_table_columns_to_match_set",
            "kwargs": {
                "column_set": [
                    "ticket_id", "customer_id", "category", "priority",
                    "channel", "subject", "body", "sentiment_score",
                    "created_at", "updated_at", "status", "assigned_to",
                    "resolution_time_minutes", "tags",
                ],
            },
        })

        # ── Primary key uniqueness ──
        self._expectations.append({
            "type": "expect_column_values_to_be_unique",
            "kwargs": {"column": "ticket_id"},
        })

        # ── Not-null checks ──
        for col in ["ticket_id", "category", "body", "created_at"]:
            self._expectations.append({
                "type": "expect_column_values_to_not_be_null",
                "kwargs": {"column": col},
            })

        # ── Value set checks ──
        self._expectations.append({
            "type": "expect_column_values_to_be_in_set",
            "kwargs": {
                "column": "category",
                "value_set": [
                    "billing", "technical_support", "account_management",
                    "product_inquiry", "complaint",
                ],
            },
        })
        self._expectations.append({
            "type": "expect_column_values_to_be_in_set",
            "kwargs": {
                "column": "priority",
                "value_set": ["critical", "high", "medium", "low"],
                "mostly": 0.95,  # Allow some nulls in bronze
            },
        })
        self._expectations.append({
            "type": "expect_column_values_to_be_in_set",
            "kwargs": {
                "column": "status",
                "value_set": ["open", "in_progress", "resolved", "closed"],
            },
        })
        self._expectations.append({
            "type": "expect_column_values_to_be_in_set",
            "kwargs": {
                "column": "channel",
                "value_set": ["email", "chat", "phone", "web_form", "api"],
            },
        })

        # ── Range checks ──
        self._expectations.append({
            "type": "expect_column_values_to_be_between",
            "kwargs": {
                "column": "sentiment_score",
                "min_value": -1.0,
                "max_value": 1.0,
                "mostly": 0.95,
            },
        })

        # ── String format checks ──
        self._expectations.append({
            "type": "expect_column_values_to_match_regex",
            "kwargs": {
                "column": "ticket_id",
                "regex": r"^TKT-\d{6}$",
            },
        })

        # ── Row count check ──
        self._expectations.append({
            "type": "expect_table_row_count_to_be_between",
            "kwargs": {"min_value": 100, "max_value": 100000},
        })

    def validate(self, df) -> SuiteResult:
        """
        Run all expectations against a PySpark DataFrame.
        Returns a SuiteResult with pass/fail for each expectation.
        """
        from datetime import datetime
        import re

        results: list[ExpectationResult] = []
        columns = set(df.columns)
        row_count = df.count()

        for exp in self._expectations:
            exp_type = exp["type"]
            kwargs = exp["kwargs"]
            result = self._evaluate_expectation(exp_type, kwargs, df, columns, row_count)
            results.append(result)

        passed = sum(1 for r in results if r.success)
        failed = len(results) - passed

        return SuiteResult(
            suite_name=self.suite_name,
            success=failed == 0,
            total_expectations=len(results),
            passed=passed,
            failed=failed,
            results=results,
            run_timestamp=datetime.now().isoformat(),
        )

    def _evaluate_expectation(
        self, exp_type: str, kwargs: dict, df, columns: set, row_count: int,
    ) -> ExpectationResult:
        """Evaluate a single expectation against the DataFrame."""
        from pyspark.sql import functions as F
        import re

        try:
            if exp_type == "expect_table_columns_to_match_set":
                expected = set(kwargs["column_set"])
                missing = expected - columns
                extra = columns - expected - {"_ingested_at", "_source_file", "_batch_id",
                                               "created_date", "created_hour", "body_length", "tag_count"}
                success = len(missing) == 0
                return ExpectationResult(
                    expectation=exp_type, column=None, success=success,
                    observed_value={"missing": list(missing), "extra": list(extra)},
                    details=f"Missing columns: {missing}" if missing else "All expected columns present",
                )

            elif exp_type == "expect_column_values_to_be_unique":
                col = kwargs["column"]
                if col not in columns:
                    return ExpectationResult(exp_type, col, False, None, f"Column {col} not found")
                total = df.count()
                distinct = df.select(col).distinct().count()
                success = total == distinct
                return ExpectationResult(
                    exp_type, col, success,
                    {"total": total, "distinct": distinct},
                    f"{total - distinct} duplicates found" if not success else "All values unique",
                )

            elif exp_type == "expect_column_values_to_not_be_null":
                col = kwargs["column"]
                if col not in columns:
                    return ExpectationResult(exp_type, col, False, None, f"Column {col} not found")
                null_count = df.filter(F.col(col).isNull()).count()
                success = null_count == 0
                return ExpectationResult(
                    exp_type, col, success,
                    {"null_count": null_count, "null_pct": null_count / row_count if row_count else 0},
                    f"{null_count} null values" if not success else "No nulls",
                )

            elif exp_type == "expect_column_values_to_be_in_set":
                col = kwargs["column"]
                value_set = kwargs["value_set"]
                mostly = kwargs.get("mostly", 1.0)
                if col not in columns:
                    return ExpectationResult(exp_type, col, False, None, f"Column {col} not found")
                non_null = df.filter(F.col(col).isNotNull())
                invalid = non_null.filter(~F.col(col).isin(value_set)).count()
                non_null_count = non_null.count()
                valid_pct = (non_null_count - invalid) / non_null_count if non_null_count else 1.0
                success = valid_pct >= mostly
                return ExpectationResult(
                    exp_type, col, success,
                    {"invalid_count": invalid, "valid_pct": round(valid_pct, 4)},
                    f"{invalid} values outside allowed set" if invalid else "All values in set",
                )

            elif exp_type == "expect_column_values_to_be_between":
                col = kwargs["column"]
                min_val = kwargs["min_value"]
                max_val = kwargs["max_value"]
                mostly = kwargs.get("mostly", 1.0)
                if col not in columns:
                    return ExpectationResult(exp_type, col, False, None, f"Column {col} not found")
                non_null = df.filter(F.col(col).isNotNull())
                out_of_range = non_null.filter(
                    (F.col(col) < min_val) | (F.col(col) > max_val)
                ).count()
                non_null_count = non_null.count()
                valid_pct = (non_null_count - out_of_range) / non_null_count if non_null_count else 1.0
                success = valid_pct >= mostly
                return ExpectationResult(
                    exp_type, col, success,
                    {"out_of_range": out_of_range, "valid_pct": round(valid_pct, 4)},
                )

            elif exp_type == "expect_column_values_to_match_regex":
                col = kwargs["column"]
                regex = kwargs["regex"]
                if col not in columns:
                    return ExpectationResult(exp_type, col, False, None, f"Column {col} not found")
                non_null = df.filter(F.col(col).isNotNull())
                non_matching = non_null.filter(~F.col(col).rlike(regex)).count()
                success = non_matching == 0
                return ExpectationResult(
                    exp_type, col, success,
                    {"non_matching": non_matching},
                    f"{non_matching} values don't match {regex}" if not success else "All match",
                )

            elif exp_type == "expect_table_row_count_to_be_between":
                min_val = kwargs["min_value"]
                max_val = kwargs["max_value"]
                success = min_val <= row_count <= max_val
                return ExpectationResult(
                    exp_type, None, success,
                    {"row_count": row_count, "expected_range": [min_val, max_val]},
                )

            else:
                return ExpectationResult(exp_type, None, False, None, f"Unknown expectation: {exp_type}")

        except Exception as e:
            return ExpectationResult(exp_type, kwargs.get("column"), False, None, f"Error: {e}")
