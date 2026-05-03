"""
Track 3 - Spark Ingestion Pipeline
Medallion architecture: Bronze -> Silver -> Gold
"""

from __future__ import annotations

import os
import yaml
from datetime import datetime
from typing import Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    TimestampType, ArrayType, IntegerType, BooleanType,
)

from src.reporting.metrics_collector import MetricsCollector


def load_config(path: str = "config/pipeline_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_spark_session(config: dict) -> SparkSession:
    """Create or retrieve a SparkSession from config."""
    spark_cfg = config["spark"]
    return (
        SparkSession.builder
        .appName(spark_cfg["app_name"])
        .master(spark_cfg["master"])
        .config("spark.sql.shuffle.partitions", spark_cfg["shuffle_partitions"])
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


# ── Schema Definitions ──────────────────────────────────────────────

TICKET_SCHEMA = StructType([
    StructField("ticket_id", StringType(), False),
    StructField("customer_id", StringType(), True),
    StructField("category", StringType(), True),
    StructField("priority", StringType(), True),
    StructField("channel", StringType(), True),
    StructField("subject", StringType(), True),
    StructField("body", StringType(), True),
    StructField("sentiment_score", DoubleType(), True),
    StructField("created_at", StringType(), True),
    StructField("updated_at", StringType(), True),
    StructField("status", StringType(), True),
    StructField("assigned_to", StringType(), True),
    StructField("resolution_time_minutes", IntegerType(), True),
    StructField("tags", ArrayType(StringType()), True),
])

CUSTOMER_SCHEMA = StructType([
    StructField("customer_id", StringType(), False),
    StructField("name", StringType(), True),
    StructField("email", StringType(), True),
    StructField("plan", StringType(), True),
    StructField("region", StringType(), True),
    StructField("signup_date", StringType(), True),
    StructField("monthly_spend", DoubleType(), True),
    StructField("ticket_count", IntegerType(), True),
    StructField("is_active", BooleanType(), True),
])


# ── Bronze Layer: Raw Ingestion ─────────────────────────────────────

class BronzeLayer:
    """Ingest raw data with minimal transformation — append metadata only."""

    def __init__(self, spark: SparkSession, config: dict, metrics: MetricsCollector):
        self.spark = spark
        self.config = config
        self.bronze_path = config["lakehouse"]["bronze_path"]
        self.metrics = metrics

    def ingest_tickets(self, source_path: Optional[str] = None) -> DataFrame:
        path = source_path or self.config["ingestion"]["raw_tickets_path"]
        self.metrics.record_event("bronze_ingestion_start", {"source": "tickets"})

        df = (
            self.spark.read
            .schema(TICKET_SCHEMA)
            .option("multiline", "true")
            .json(path)
        )

        # Add ingestion metadata
        df_bronze = df.withColumns({
            "_ingested_at": F.current_timestamp(),
            "_source_file": F.lit(path),
            "_batch_id": F.lit(datetime.now().strftime("%Y%m%d_%H%M%S")),
        })

        out_path = os.path.join(self.bronze_path, "tickets")
        df_bronze.write.mode("overwrite").parquet(out_path)

        count = df_bronze.count()
        self.metrics.record_event("bronze_ingestion_complete", {
            "source": "tickets", "record_count": count,
        })
        print(f"[Bronze] Ingested {count} tickets -> {out_path}")
        return df_bronze

    def ingest_customers(self, source_path: Optional[str] = None) -> DataFrame:
        path = source_path or self.config["ingestion"]["raw_customers_path"]
        self.metrics.record_event("bronze_ingestion_start", {"source": "customers"})

        df = (
            self.spark.read
            .schema(CUSTOMER_SCHEMA)
            .option("header", "true")
            .csv(path)
        )

        df_bronze = df.withColumns({
            "_ingested_at": F.current_timestamp(),
            "_source_file": F.lit(path),
        })

        out_path = os.path.join(self.bronze_path, "customers")
        df_bronze.write.mode("overwrite").parquet(out_path)

        count = df_bronze.count()
        self.metrics.record_event("bronze_ingestion_complete", {
            "source": "customers", "record_count": count,
        })
        print(f"[Bronze] Ingested {count} customers -> {out_path}")
        return df_bronze


# ── Silver Layer: Cleaned & Enriched ────────────────────────────────

class SilverLayer:
    """Clean, validate, and enrich bronze data."""

    def __init__(self, spark: SparkSession, config: dict, metrics: MetricsCollector):
        self.spark = spark
        self.config = config
        self.silver_path = config["lakehouse"]["silver_path"]
        self.metrics = metrics

    def process_tickets(self, df_bronze: DataFrame) -> DataFrame:
        self.metrics.record_event("silver_processing_start", {"source": "tickets"})

        df_silver = (
            df_bronze
            # Parse timestamps
            .withColumn("created_at", F.to_timestamp("created_at"))
            .withColumn("updated_at", F.to_timestamp("updated_at"))
            # Standardize category
            .withColumn("category", F.lower(F.trim(F.col("category"))))
            # Fill null priorities with 'medium'
            .withColumn("priority", F.coalesce(F.col("priority"), F.lit("medium")))
            # Clamp sentiment score to [-1, 1]
            .withColumn(
                "sentiment_score",
                F.when(F.col("sentiment_score") > 1.0, F.lit(1.0))
                .when(F.col("sentiment_score") < -1.0, F.lit(-1.0))
                .otherwise(F.col("sentiment_score")),
            )
            # Filter out records with empty customer_id
            .filter(F.col("customer_id").isNotNull() & (F.col("customer_id") != ""))
            # Derive fields
            .withColumn("created_date", F.to_date("created_at"))
            .withColumn("created_hour", F.hour("created_at"))
            .withColumn("body_length", F.length("body"))
            .withColumn("tag_count", F.size("tags"))
            # Drop ingestion metadata columns
            .drop("_source_file", "_batch_id")
        )

        out_path = os.path.join(self.silver_path, "tickets")
        df_silver.write.mode("overwrite").parquet(out_path)

        count = df_silver.count()
        self.metrics.record_event("silver_processing_complete", {
            "source": "tickets", "record_count": count,
        })
        print(f"[Silver] Processed {count} tickets -> {out_path}")
        return df_silver

    def process_customers(self, df_bronze: DataFrame) -> DataFrame:
        self.metrics.record_event("silver_processing_start", {"source": "customers"})

        df_silver = (
            df_bronze
            .withColumn("signup_date", F.to_date("signup_date"))
            .withColumn("plan", F.lower(F.trim(F.col("plan"))))
            .filter(F.col("customer_id").isNotNull() & (F.col("customer_id") != ""))
            .drop("_source_file")
        )

        out_path = os.path.join(self.silver_path, "customers")
        df_silver.write.mode("overwrite").parquet(out_path)

        count = df_silver.count()
        self.metrics.record_event("silver_processing_complete", {
            "source": "customers", "record_count": count,
        })
        print(f"[Silver] Processed {count} customers -> {out_path}")
        return df_silver


# ── Gold Layer: Aggregated & AI-Ready ───────────────────────────────

class GoldLayer:
    """Produce curated, aggregated datasets for AI and reporting."""

    def __init__(self, spark: SparkSession, config: dict, metrics: MetricsCollector):
        self.spark = spark
        self.config = config
        self.gold_path = config["lakehouse"]["gold_path"]
        self.metrics = metrics

    def build_ticket_summary(self, df_tickets: DataFrame, df_customers: DataFrame) -> DataFrame:
        """Join tickets with customers and compute daily aggregates."""
        self.metrics.record_event("gold_aggregation_start", {"dataset": "ticket_summary"})

        df_enriched = df_tickets.join(
            df_customers.select("customer_id", "plan", "region"),
            on="customer_id",
            how="left",
        )

        df_summary = (
            df_enriched
            .groupBy("created_date", "category", "priority", "plan", "region")
            .agg(
                F.count("ticket_id").alias("ticket_count"),
                F.avg("sentiment_score").alias("avg_sentiment"),
                F.avg("resolution_time_minutes").alias("avg_resolution_minutes"),
                F.countDistinct("customer_id").alias("unique_customers"),
                F.sum(F.when(F.col("status") == "resolved", 1).otherwise(0)).alias("resolved_count"),
            )
            .withColumn("resolution_rate", F.col("resolved_count") / F.col("ticket_count"))
        )

        out_path = os.path.join(self.gold_path, "ticket_summary")
        df_summary.write.mode("overwrite").parquet(out_path)

        count = df_summary.count()
        self.metrics.record_event("gold_aggregation_complete", {
            "dataset": "ticket_summary", "record_count": count,
        })
        print(f"[Gold] Built ticket_summary ({count} rows) -> {out_path}")
        return df_summary

    def build_ai_dataset(self, df_tickets: DataFrame) -> DataFrame:
        """Prepare dataset optimized for AI agent consumption."""
        self.metrics.record_event("gold_aggregation_start", {"dataset": "ai_dataset"})

        df_ai = (
            df_tickets
            .filter(F.col("body").isNotNull())
            .select(
                "ticket_id", "customer_id", "category", "priority",
                "body", "sentiment_score", "status", "created_at",
            )
            .withColumn("text_for_embedding", F.concat_ws(
                " | ",
                F.col("category"),
                F.col("priority"),
                F.col("body"),
            ))
        )

        out_path = os.path.join(self.gold_path, "ai_dataset")
        df_ai.write.mode("overwrite").parquet(out_path)

        count = df_ai.count()
        self.metrics.record_event("gold_aggregation_complete", {
            "dataset": "ai_dataset", "record_count": count,
        })
        print(f"[Gold] Built ai_dataset ({count} rows) -> {out_path}")
        return df_ai


# ── Pipeline Orchestrator ───────────────────────────────────────────

def run_pipeline(config_path: str = "config/pipeline_config.yaml") -> dict:
    """Execute the full Bronze -> Silver -> Gold pipeline."""
    config = load_config(config_path)
    spark = get_spark_session(config)
    spark.sparkContext.setLogLevel(config["spark"]["log_level"])
    metrics = MetricsCollector()

    try:
        # Bronze
        bronze = BronzeLayer(spark, config, metrics)
        df_tickets_bronze = bronze.ingest_tickets()
        df_customers_bronze = bronze.ingest_customers()

        # Silver
        silver = SilverLayer(spark, config, metrics)
        df_tickets_silver = silver.process_tickets(df_tickets_bronze)
        df_customers_silver = silver.process_customers(df_customers_bronze)

        # Gold
        gold = GoldLayer(spark, config, metrics)
        df_summary = gold.build_ticket_summary(df_tickets_silver, df_customers_silver)
        df_ai = gold.build_ai_dataset(df_tickets_silver)

        result = {
            "status": "success",
            "bronze_tickets": df_tickets_bronze.count(),
            "silver_tickets": df_tickets_silver.count(),
            "gold_summary_rows": df_summary.count(),
            "gold_ai_rows": df_ai.count(),
            "metrics": metrics.get_summary(),
        }
        print(f"\n Pipeline complete: {result}")
        return result

    except Exception as e:
        metrics.record_event("pipeline_error", {"error": str(e)})
        print(f"Pipeline failed: {e}")
        raise
    finally:
        spark.stop()


if __name__ == "__main__":
    from src.data_engineering.simulate_data import generate_all_data
    generate_all_data()
    run_pipeline()
