"""
Track 3/5 - Run Great Expectations Validations
Validates data at each layer of the lakehouse.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

from src.data_quality.expectations import TicketExpectationSuite, SuiteResult


def run_ticket_validations(spark, config: dict) -> dict[str, SuiteResult]:
    """Run validation suites against Bronze and Silver ticket data."""
    results = {}

    suite = TicketExpectationSuite("ticket_quality_suite")

    # Validate Bronze
    bronze_path = os.path.join(config["lakehouse"]["bronze_path"], "tickets")
    if os.path.exists(bronze_path):
        df_bronze = spark.read.parquet(bronze_path)
        bronze_result = suite.validate(df_bronze)
        results["bronze_tickets"] = bronze_result
        _print_result("Bronze Tickets", bronze_result)

    # Validate Silver
    silver_path = os.path.join(config["lakehouse"]["silver_path"], "tickets")
    if os.path.exists(silver_path):
        df_silver = spark.read.parquet(silver_path)
        silver_result = suite.validate(df_silver)
        results["silver_tickets"] = silver_result
        _print_result("Silver Tickets", silver_result)

    # Persist validation results
    _save_results(results)
    return results


def _print_result(layer: str, result: SuiteResult) -> None:
    """Pretty-print validation results."""
    status = "PASSED" if result.success else "FAILED"
    print(f"\n{'='*60}")
    print(f"  {layer} Validation: {status}")
    print(f"  Pass Rate: {result.pass_rate:.1%}")
    print(f"  ({result.passed}/{result.total_expectations} expectations passed)")
    print(f"{'='*60}")

    for r in result.results:
        icon = "✓" if r.success else "✗"
        col_info = f" [{r.column}]" if r.column else ""
        print(f"  {icon} {r.expectation}{col_info}")
        if not r.success:
            print(f"    → {r.details}")
            print(f"    → Observed: {r.observed_value}")


def _save_results(results: dict[str, SuiteResult]) -> None:
    """Persist validation results as JSON for audit and reporting."""
    os.makedirs("data/quality_reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {}
    for layer, suite_result in results.items():
        report[layer] = {
            "suite_name": suite_result.suite_name,
            "success": suite_result.success,
            "pass_rate": round(suite_result.pass_rate, 4),
            "total": suite_result.total_expectations,
            "passed": suite_result.passed,
            "failed": suite_result.failed,
            "timestamp": suite_result.run_timestamp,
            "details": [
                {
                    "expectation": r.expectation,
                    "column": r.column,
                    "success": r.success,
                    "observed": str(r.observed_value),
                    "details": r.details,
                }
                for r in suite_result.results
            ],
        }

    path = f"data/quality_reports/validation_{timestamp}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nValidation report saved -> {path}")


if __name__ == "__main__":
    import yaml
    from pyspark.sql import SparkSession

    with open("config/pipeline_config.yaml") as f:
        config = yaml.safe_load(f)

    spark = (
        SparkSession.builder
        .appName("DataQualityValidation")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        run_ticket_validations(spark, config)
    finally:
        spark.stop()
