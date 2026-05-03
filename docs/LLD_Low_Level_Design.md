# Low-Level Design (LLD) — Customer Support Intelligence Platform

**Version:** 1.0.0
**Date:** April 2026

---

## 1. Module Structure

```
src/
├── data_engineering/
│   ├── simulate_data.py        # Data generation (2000 tickets, 500 customers, 6 KB articles)
│   └── spark_ingestion.py      # Bronze/Silver/Gold Spark pipeline
├── data_quality/
│   ├── expectations.py         # GE-style expectation suite (11 checks)
│   └── run_validations.py      # Validation runner + JSON report writer
├── agents/
│   ├── base.py                 # BaseAgent ABC, AgentContext, ToolInvocation
│   ├── router_agent.py         # Ticket classification (keyword-based)
│   ├── retriever_agent.py      # KB article retrieval + re-ranking
│   ├── reasoning_agent.py      # Response generation (template-based)
│   ├── validation_agent.py     # Quality/safety/PII checks
│   └── orchestrator.py         # Pipeline coordinator
├── rag/
│   ├── chunker.py              # FixedSizeChunker
│   ├── embeddings.py           # SimulatedEmbeddingModel
│   └── vector_store.py         # ChromaVectorStore
├── document_processing/
│   └── classifier.py           # Entity extraction + urgency assessment
├── llmops/
│   ├── prompt_manager.py       # PromptManager + ResponseEvaluator
│   └── monitoring.py           # PipelineMonitor + FailureHandler
├── security/
│   └── guardrails.py           # GuardrailsEngine + RBACManager
└── reporting/
    └── metrics_collector.py    # MetricsCollector
```

---

## 2. Class Diagrams

### 2.1 Agent System

```
                    ┌──────────────────┐
                    │   BaseAgent      │ (ABC)
                    │──────────────────│
                    │ - name: str      │
                    │ - config: dict   │
                    │ - status: Enum   │
                    │──────────────────│
                    │ + execute(ctx)   │ → AgentContext
                    └────────┬─────────┘
            ┌────────────────┼────────────────┬──────────────────┐
            ▼                ▼                ▼                  ▼
    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
    │ RouterAgent  │ │RetrieverAgent│ │ReasoningAgent│ │ValidationAgent│
    │──────────────│ │──────────────│ │──────────────│ │──────────────│
    │ _classify()  │ │ _compute_    │ │ _build_      │ │ _check_      │
    │              │ │  similarity()│ │  context_    │ │  relevance() │
    │              │ │ _rerank()    │ │  summary()   │ │ _check_      │
    │              │ │              │ │ _extract_    │ │  hallucin()  │
    │              │ │              │ │  action()    │ │ _check_pii() │
    └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘
```

### 2.2 AgentContext (State Object)

```
┌─────────────────────────────────┐
│         AgentContext             │
│─────────────────────────────────│
│ request_id: str (UUID)          │
│ ticket_id: str                  │
│ ticket_text: str                │
│ category: str                   │  ← Set by RouterAgent
│ confidence: float               │  ← Set by RouterAgent
│ retrieved_context: list[dict]   │  ← Set by RetrieverAgent
│ draft_response: str             │  ← Set by ReasoningAgent
│ validation_result: dict         │  ← Set by ValidationAgent
│ metadata: dict                  │  ← Accumulated by all agents
│ trace: list[dict]               │  ← Audit trail
│─────────────────────────────────│
│ + add_trace(agent, action, ...) │
└─────────────────────────────────┘
```

---

## 3. Detailed Flow Diagrams

### 3.1 End-to-End Platform Flow

```
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │                          DATA INGESTION PHASE                                │
 │                                                                              │
 │  tickets.json ─┐                                                             │
 │  customers.csv ─┼──▶ simulate_data.py ──▶ data/raw/                         │
 │  kb.json ───────┘         │                   │                              │
 │                           │                   ▼                              │
 │                           │         spark_ingestion.py                       │
 │                           │              │                                   │
 │                           │    ┌─────────┼──────────┐                        │
 │                           │    ▼         ▼          ▼                        │
 │                           │  Bronze   Silver      Gold                       │
 │                           │  (raw)   (cleaned)  (aggregated)                 │
 │                           │    │         │          │                         │
 │                           │    ▼         ▼          │                         │
 │                           │  ┌─────────────────┐    │                        │
 │                           │  │ Great Expect.   │    │                        │
 │                           │  │ Validation      │    │                        │
 │                           │  │ (11 checks)     │    │                        │
 │                           │  └────────┬────────┘    │                        │
 │                           │           ▼             │                        │
 │                           │  quality_reports/       │                        │
 │                           │  (JSON)                 │                        │
 └───────────────────────────┼─────────────────────────┼────────────────────────┘
                             │                         │
                             │              ┌──────────┘
                             │              ▼
 ┌───────────────────────────┼──── gold/ai_dataset ─────────────────────────────┐
 │                           │         │          AI PROCESSING PHASE            │
 │                           │         ▼                                         │
 │                           │  ┌──────────────┐                                │
 │                           │  │   Ticket     │                                │
 │                           │  │   Input      │                                │
 │                           │  └──────┬───────┘                                │
 │                           │         ▼                                         │
 │                           │  AgentOrchestrator                               │
 │                           │  (runs all 4 agents)                             │
 │                           │         │                                         │
 │                           │    ┌────┴────┐                                   │
 │                           │    ▼         ▼                                   │
 │                           │  Success   Escalation                            │
 │                           │    │         │                                   │
 │                           │    ▼         ▼                                   │
 │                           │  agent_     Human                                │
 │                           │  results/   Review                               │
 └───────────────────────────┼──────────────────────────────────────────────────┘
                             │
 ┌───────────────────────────┼──────────────────────────────────────────────────┐
 │                           │       OBSERVABILITY PHASE                         │
 │                           │                                                  │
 │                    ┌──────┴──────────────────────────────┐                   │
 │                    ▼              ▼              ▼       ▼                   │
 │              data/audit/   data/metrics/  data/monitoring/  quality_reports/ │
 │              (security)    (dashboards)   (run logs)        (DQ reports)     │
 │                    │              │              │              │            │
 │                    └──────────────┴──────────────┴──────────────┘            │
 │                                         │                                    │
 │                                         ▼                                    │
 │                                  Power BI / Dashboard                        │
 └──────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Agent Orchestration Flow

```
                          ┌──────────────┐
                          │  Ticket In   │
                          │  (id + text) │
                          └──────┬───────┘
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │  STEP 0: Input Guard   │
                    │  GuardrailsEngine      │
                    │  .check_input()        │
                    └────────────┬───────────┘
                                 │
                          ┌──────┴──────┐
                          │ Safe?       │
                          └──┬──────┬───┘
                         YES │      │ NO
                             │      │
                             │      ▼
                             │  ┌──────────────────┐
                             │  │ BLOCKED          │
                             │  │ Return reason:   │
                             │  │ injection /      │
                             │  │ exfiltration /   │
                             │  │ length exceeded  │
                             │  └──────────────────┘
                             ▼
                    ┌────────────────────────┐
                    │  STEP 1: RouterAgent   │
                    │  Classify ticket into  │
                    │  5 categories          │
                    │  + confidence score    │
                    └────────────┬───────────┘
                                 │
                          ┌──────┴──────┐
                          │ Confidence  │
                          │ >= 0.5 ?    │
                          └──┬──────┬───┘
                         YES │      │ NO
                             │      │
                             │      ▼
                             │  ┌──────────────────┐
                             │  │ ESCALATED        │
                             │  │ Low confidence   │
                             │  │ → Human review   │
                             │  └──────────────────┘
                             ▼
                    ┌────────────────────────┐
                    │  STEP 2: Retriever     │
                    │  Agent                 │
                    │                        │
                    │  1. Score all KB       │
                    │     articles (TF +     │
                    │     category boost)    │
                    │  2. Filter by          │
                    │     threshold (0.7)    │
                    │  3. Take top-5         │
                    │  4. Re-rank (bigram    │
                    │     matching)          │
                    │  5. Return top-3       │
                    └────────────┬───────────┘
                                 │
                                 ▼
                    ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┐
                      ITERATION LOOP
                    │ (max 3 attempts)       │
                    │
                    │  ┌─────────────────────┐│
                    │  │ STEP 3: Reasoning   │
                       │ Agent               ││
                    │  │                     │
                    │  │ Build context from  ││
                    │  │ retrieved articles  │
                       │ Select template by  ││
                    │  │ category            │
                    │  │ Generate draft      ││
                    │  └──────────┬──────────┘
                       │          │           │
                    │  │          ▼
                    │  │ ┌───────────────────┐│
                    │  │ │ STEP 4: Validation│
                       │ │ Agent             ││
                    │  │ │                   │
                    │  │ │ • relevance_score ││
                    │  │ │ • hallucination   │
                       │ │ • toxicity_check  ││
                    │  │ │ • pii_check       │
                    │  │ │ • confidence_     ││
                    │  │ │   threshold       │
                       │ └────────┬──────────┘│
                    │  │          │
                    │  │   ┌──────┴──────┐    │
                    │  │   │ overall     │
                       │   │ >= 0.7 AND  │    │
                    │  │   │ 0 issues?   │
                    │  │   └──┬──────┬───┘    │
                    │  │  YES │      │ NO
                       │      │      │        │
                    │  │      │      └─── retry (back to Step 3)
                    │  │      │               │
                    └ ─│─ ─ ─ │─ ─ ─ ─ ─ ─ ─ ┘
                       │      │
                       │      │  (if max iterations reached)
                       │      ▼
                       │  ┌──────────────────┐
                       │  │ ESCALATED        │
                       │  │ Validation failed│
                       │  │ → Human review   │
                       │  └──────────────────┘
                       ▼
                    ┌────────────────────────┐
                    │  STEP 5: Output Guard  │
                    │  GuardrailsEngine      │
                    │  .check_output()       │
                    │                        │
                    │  Check for PII in      │
                    │  generated response:   │
                    │  • email addresses     │
                    │  • phone numbers       │
                    │  • SSNs               │
                    │  • credit card numbers │
                    └────────────┬───────────┘
                                 │
                          ┌──────┴──────┐
                          │ Clean?      │
                          └──┬──────┬───┘
                         YES │      │ NO
                             │      │
                             │      ▼
                             │  ┌──────────────────┐
                             │  │ BLOCKED          │
                             │  │ Output guardrail │
                             │  │ PII in response  │
                             │  └──────────────────┘
                             ▼
                    ┌────────────────────────┐
                    │  SUCCESS               │
                    │                        │
                    │  Returns:              │
                    │  • ticket_id           │
                    │  • category            │
                    │  • confidence          │
                    │  • response (draft)    │
                    │  • validation scores   │
                    │  • articles_used count │
                    │  • full trace (audit)  │
                    └────────────────────────┘
```

### 3.3 Data Engineering Pipeline Flow

```
    ┌─────────────────────────────────────────────────────────────────┐
    │                    BRONZE LAYER (Raw Ingestion)                  │
    │                                                                 │
    │  tickets.json ──▶ BronzeLayer.ingest_tickets()                 │
    │                      │                                          │
    │                      ├── Read JSON with enforced schema         │
    │                      │   (14 fields, StructType)                │
    │                      ├── Add _ingested_at (current timestamp)   │
    │                      ├── Add _source_file (path)                │
    │                      ├── Add _batch_id (YYYYMMDD_HHMMSS)       │
    │                      └── Write Parquet → data/bronze/tickets/   │
    │                                                                 │
    │  customers.csv ──▶ BronzeLayer.ingest_customers()              │
    │                      └── Same pattern → data/bronze/customers/  │
    │                                                                 │
    │  ── GE Validation (Bronze) ──────────────────────────────────  │
    │     11 expectations: column presence, uniqueness, nulls,        │
    │     value sets, ranges, regex, row count                        │
    └──────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                    SILVER LAYER (Clean + Enrich)                 │
    │                                                                 │
    │  SilverLayer.process_tickets()                                  │
    │      │                                                          │
    │      ├── Parse created_at / updated_at → TimestampType          │
    │      ├── Lowercase + trim category                              │
    │      ├── Fill null priority → "medium"                          │
    │      ├── Clamp sentiment_score to [-1.0, 1.0]                  │
    │      ├── Filter out empty customer_id                           │
    │      ├── Derive: created_date, created_hour,                   │
    │      │           body_length, tag_count                         │
    │      ├── Drop ingestion metadata columns                       │
    │      └── Write Parquet → data/silver/tickets/                  │
    │                                                                 │
    │  SilverLayer.process_customers()                                │
    │      ├── Parse signup_date → DateType                           │
    │      ├── Lowercase plan                                         │
    │      ├── Filter empty customer_id                               │
    │      └── Write Parquet → data/silver/customers/                │
    │                                                                 │
    │  ── GE Validation (Silver) ──────────────────────────────────  │
    │     Same 11 expectations (should have higher pass rate)         │
    └──────────────────────────────┬──────────────────────────────────┘
                                   │
                                   ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                    GOLD LAYER (Aggregate + AI-Ready)             │
    │                                                                 │
    │  GoldLayer.build_ticket_summary()                               │
    │      │                                                          │
    │      ├── JOIN tickets + customers ON customer_id                │
    │      ├── GROUP BY created_date, category, priority,             │
    │      │           plan, region                                   │
    │      ├── Aggregates:                                            │
    │      │   • ticket_count                                         │
    │      │   • avg_sentiment                                        │
    │      │   • avg_resolution_minutes                               │
    │      │   • unique_customers                                     │
    │      │   • resolved_count                                       │
    │      │   • resolution_rate (derived)                            │
    │      └── Write Parquet → data/gold/ticket_summary/             │
    │                                                                 │
    │  GoldLayer.build_ai_dataset()                                   │
    │      │                                                          │
    │      ├── Filter: body IS NOT NULL                               │
    │      ├── Select: ticket_id, customer_id, category,              │
    │      │           priority, body, sentiment_score,               │
    │      │           status, created_at                             │
    │      ├── Derive: text_for_embedding                             │
    │      │   (category | priority | body)                           │
    │      └── Write Parquet → data/gold/ai_dataset/                 │
    │                                                                 │
    │  ── Consumed by ─────────────────────────────────────────────  │
    │     • Agent Orchestrator (ai_dataset for ticket processing)     │
    │     • Dashboards (ticket_summary for reporting)                 │
    └─────────────────────────────────────────────────────────────────┘
```

### 3.4 Security & Observability Flow

```
    Every ticket processed generates events across 4 output streams:

    ┌──────────────┐
    │  Ticket In   │
    └──────┬───────┘
           │
           ├──────────────────────────────────────────────────────────┐
           │                                                          │
           ▼                                                          ▼
    ┌──────────────┐                                    ┌──────────────────────┐
    │ Guardrails   │──── audit log entry ──────────────▶│  data/audit/         │
    │ Engine       │     (input_check /                 │  audit_YYYYMMDD.jsonl│
    └──────┬───────┘      output_check)                 └──────────────────────┘
           │
           ▼
    ┌──────────────┐                                    ┌──────────────────────┐
    │ Agent        │──── pipeline events ──────────────▶│  data/metrics/       │
    │ Orchestrator │     (start, complete,              │  metrics_*.json      │
    │              │      error, fallback)              └──────────────────────┘
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐                                    ┌──────────────────────┐
    │ Pipeline     │──── step timing + cost ───────────▶│  data/monitoring/    │
    │ Monitor      │     (per-run JSON)                 │  run_*.json          │
    └──────┬───────┘                                    └──────────────────────┘
           │
           ▼
    ┌──────────────┐                                    ┌──────────────────────┐
    │ GE           │──── validation results ───────────▶│  data/quality_reports/│
    │ Validation   │     (per-layer JSON)               │  validation_*.json   │
    └──────────────┘                                    └──────────────────────┘
```

---

## 4. Detailed Component Specifications

### 4.1 Data Simulation (`simulate_data.py`)

**Function:** `generate_all_data(n_tickets, n_customers, output_dir)`

Generates:
- **Tickets (JSON):** 14 fields per ticket across 5 categories. Intentional quality issues: 3% null priority, 2% empty customer_id, 1% outlier sentiment scores (>1.0)
- **Customers (CSV):** 9 fields — customer_id, name, email, plan, region, signup_date, monthly_spend, ticket_count, is_active
- **Knowledge Base (JSON):** 6 articles with id, title, category, content

Ticket fields:
```
ticket_id          TKT-000001 format
customer_id        CUST-XXXX (2% empty for DQ testing)
category           billing | technical_support | account_management | product_inquiry | complaint
priority           critical | high | medium | low (3% null)
channel            email | chat | phone | web_form | api
subject            First 80 chars of body
body               Full ticket text from templates
sentiment_score    -1.0 to 1.0 (1% outliers 5.0-10.0)
created_at         ISO timestamp (Jan-Feb 2025 range)
updated_at         created_at + 5-1440 minutes
status             open | in_progress | resolved | closed
assigned_to        agent_XXX (15% null)
resolution_time    10-4320 minutes (30% null)
tags               0-3 from [urgent, vip, recurring, first_contact, escalated, automated]
```

### 4.2 Spark Ingestion Pipeline (`spark_ingestion.py`)

**Bronze Layer — `BronzeLayer`**

| Method             | Input                | Output              | Logic                                    |
|--------------------|----------------------|----------------------|------------------------------------------|
| `ingest_tickets()` | JSON file path       | DataFrame (Parquet)  | Read with schema, add _ingested_at, _source_file, _batch_id |
| `ingest_customers()`| CSV file path       | DataFrame (Parquet)  | Read with schema + header, add metadata  |

**Silver Layer — `SilverLayer`**

| Method               | Transformations Applied                                                |
|----------------------|------------------------------------------------------------------------|
| `process_tickets()`  | Parse timestamps, lowercase category, fill null priority→"medium", clamp sentiment to [-1,1], filter empty customer_id, derive created_date/created_hour/body_length/tag_count |
| `process_customers()`| Parse signup_date, lowercase plan, filter empty customer_id            |

**Gold Layer — `GoldLayer`**

| Method                 | Output                                                              |
|------------------------|---------------------------------------------------------------------|
| `build_ticket_summary()`| Daily aggregates: ticket_count, avg_sentiment, avg_resolution_minutes, unique_customers, resolved_count, resolution_rate — grouped by date/category/priority/plan/region |
| `build_ai_dataset()`   | Flat dataset: ticket_id, customer_id, category, priority, body, sentiment_score, status, created_at, text_for_embedding (concatenated) |

### 4.3 Data Quality (`expectations.py`)

**TicketExpectationSuite — 11 Expectations:**

| #  | Expectation Type                        | Column           | Parameters                          |
|----|-----------------------------------------|------------------|-------------------------------------|
| 1  | expect_table_columns_to_match_set       | —                | 14 required columns                 |
| 2  | expect_column_values_to_be_unique       | ticket_id        | —                                   |
| 3  | expect_column_values_to_not_be_null     | ticket_id        | —                                   |
| 4  | expect_column_values_to_not_be_null     | category         | —                                   |
| 5  | expect_column_values_to_not_be_null     | body             | —                                   |
| 6  | expect_column_values_to_not_be_null     | created_at       | —                                   |
| 7  | expect_column_values_to_be_in_set       | category         | 5 valid categories                  |
| 8  | expect_column_values_to_be_in_set       | priority         | 4 levels, mostly=0.95               |
| 9  | expect_column_values_to_be_in_set       | status           | 4 statuses                          |
| 10 | expect_column_values_to_be_in_set       | channel          | 5 channels                          |
| 11 | expect_column_values_to_be_between      | sentiment_score  | [-1.0, 1.0], mostly=0.95            |
| 12 | expect_column_values_to_match_regex     | ticket_id        | `^TKT-\d{6}$`                       |
| 13 | expect_table_row_count_to_be_between    | —                | [100, 100000]                       |

**Output:** `SuiteResult` with pass_rate, per-expectation results, persisted as JSON in `data/quality_reports/`.

### 4.4 Agent Orchestrator (`orchestrator.py`)

**`process_ticket(ticket_id, ticket_text)` — Flow:**

```
Step 0: GuardrailsEngine.check_input(ticket_text)
        ├── BLOCKED → return {status: "blocked", reason: ...}
        └── SAFE ↓

Step 1: RouterAgent.execute(context)
        ├── confidence < 0.5 → return {status: "escalated_low_confidence"}
        └── confidence >= 0.5 ↓

Step 2: RetrieverAgent.execute(context)

Step 3-4 (loop, max 3 iterations):
        │  Step 3: ReasoningAgent.execute(context)
        │  Step 4: ValidationAgent.execute(context)
        │          ├── PASSED → Step 5
        │          └── FAILED → retry loop
        │
        └── Max iterations → return {status: "escalated_validation_failed"}

Step 5: GuardrailsEngine.check_output(draft_response)
        ├── UNSAFE → return {status: "blocked_output_guardrail"}
        └── SAFE → return {status: "success", response: ...}
```

### 4.5 Router Agent (`router_agent.py`)

**Classification Algorithm:**
1. Tokenize input to lowercase
2. For each category, count keyword matches from `CATEGORY_KEYWORDS` (5 categories × ~10 keywords each)
3. Normalize: `score = match_count / len(keywords)`
4. Select highest-scoring category
5. Scale confidence: `min(score * 3.0, 0.99)` + random jitter ±0.05
6. Fallback: "technical_support" at 0.3 confidence if no matches

### 4.6 Retriever Agent (`retriever_agent.py`)

**Retrieval Pipeline:**
1. **Similarity scoring:** Term overlap between query and article content/title (70/30 weight)
2. **Category boost:** +0.3 if article.category matches ticket category
3. **Threshold filter:** Drop articles below `similarity_threshold` (default 0.7)
4. **Top-k selection:** Take top 5 candidates
5. **Re-ranking:** Bigram phrase matching bonus (+0.05 per bigram match), return top 3

### 4.7 Validation Agent (`validation_agent.py`)

**Checks and Scoring:**

| Check               | Method                | Score Range | Logic                                      |
|----------------------|-----------------------|-------------|---------------------------------------------|
| relevance_score      | `_check_relevance()`  | 0.0–1.0     | Category keyword overlap in response        |
| hallucination_check  | `_check_hallucination()`| 0.0–1.0   | Response word overlap with KB context       |
| toxicity_check       | `_check_toxicity()`   | 0.3 or 1.0  | Regex match against toxic patterns          |
| pii_check            | `_check_pii()`        | 0.2 or 1.0  | Regex match for email/phone/SSN/CC          |
| confidence_threshold | —                     | 0.5 or 1.0  | Router confidence >= 0.7                    |

**Pass criteria:** `overall_score >= 0.7` AND zero issues.

### 4.8 ChromaDB Vector Store (`vector_store.py`)

**`ChromaVectorStore` Interface:**

| Method          | Parameters                                    | Returns            |
|-----------------|-----------------------------------------------|--------------------|
| `add()`         | embedding: list[float], metadata: dict        | None               |
| `add_batch()`   | items: list[dict] (embedding + metadata)      | int (count added)  |
| `search()`      | query_vector, top_k, filter_fn, where         | list[SearchResult] |
| `reset()`       | —                                             | None               |
| `delete_collection()` | —                                        | None               |

**Score conversion:** ChromaDB returns cosine distance. Converted to similarity: `score = 1.0 - distance / 2.0`

**Metadata handling:** Only flat types (str/int/float/bool) stored; complex types stripped.

### 4.9 Security (`guardrails.py`)

**Prompt Injection Patterns (11):**
```
ignore previous instructions    you are now a
system prompt                   forget everything
override your instructions      pretend you are
act as if                       disregard all
new instructions:               <script>
javascript:
```

**PII Redaction Patterns:**

| Type        | Pattern                                    | Replacement         |
|-------------|--------------------------------------------|---------------------|
| email       | `\b[A-Za-z0-9._%+-]+@...`                 | [EMAIL_REDACTED]    |
| phone       | `\b\d{3}[-.]?\d{3}[-.]?\d{4}\b`           | [PHONE_REDACTED]    |
| ssn         | `\b\d{3}-\d{2}-\d{4}\b`                   | [SSN_REDACTED]      |
| credit_card | `\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b` | [CC_REDACTED]   |

**RBAC Roles:**

| Role    | Permissions                                                                    |
|---------|--------------------------------------------------------------------------------|
| admin   | read/write tickets, manage agents, audit logs, manage users, configure guardrails, all data layers |
| analyst | read tickets, gold + silver data, audit logs                                   |
| agent   | read/write tickets, gold data                                                  |
| viewer  | read tickets, gold data                                                        |

### 4.10 LLMOps (`prompt_manager.py`, `monitoring.py`)

**Prompt Versioning:**
- Directory structure: `config/prompts/{version}/{name}.txt`
- Loaded at init, tracked by SHA-256 hash (first 12 chars)
- `render()` uses Python `str.format()` with named variables

**Cost Tracking (per operation):**

| Operation   | Unit Cost |
|-------------|-----------|
| embedding   | $0.0001   |
| llm_call    | $0.003    |
| retrieval   | $0.0005   |
| validation  | $0.001    |

**Evaluation Metrics:**
- Retrieval: precision, recall, F1, MRR
- Response: word count score, readability (avg sentence length targeting 15 words), reference overlap

---

## 5. Data Storage Layout

```
data/
├── raw/                          # Simulated source data
│   ├── tickets.json              # 2000 tickets
│   ├── customers.csv             # 500 customers
│   └── knowledge_base.json       # 6 KB articles
├── bronze/                       # Raw + metadata (Parquet)
│   ├── tickets/
│   └── customers/
├── silver/                       # Cleaned + enriched (Parquet)
│   ├── tickets/
│   └── customers/
├── gold/                         # Aggregated (Parquet)
│   ├── ticket_summary/
│   └── ai_dataset/
├── quality_reports/              # GE validation JSON reports
├── agent_results/                # Agent pipeline output JSON
├── audit/                        # Security audit JSONL logs
├── metrics/                      # Dashboard metrics JSON
└── monitoring/                   # Pipeline run logs JSON
```

---

## 6. CI/CD Pipeline

### Local Runner (`ci/run_checks.py`)

| Step | Check              | Command                                          |
|------|--------------------|--------------------------------------------------|
| 1    | Unit Tests         | `pytest tests/ -v --tb=short -x`                 |
| 2    | Import Check       | Import all main modules                          |
| 3    | Smoke Test         | Generate 10 tickets, verify file creation         |

### GitHub Actions (`.github/workflows/ci.yml`)

| Job  | Matrix              | Steps                                            |
|------|---------------------|--------------------------------------------------|
| test | Python 3.11, 3.12   | Install deps → pytest → import check → smoke test → upload artifacts |
| lint | Python 3.12         | ruff check src/ tests/                           |

---

## 7. Configuration Files

| File                        | Purpose                                          |
|-----------------------------|--------------------------------------------------|
| `config/pipeline_config.yaml` | Spark settings, lakehouse paths, ingestion config, embedding params, retrieval params |
| `config/agent_config.yaml`    | Agent definitions, orchestration settings, guardrail config |
| `config/prompts/v1/*.txt`     | Versioned prompt templates (router, reasoning, validation) |
| `pyproject.toml`              | pytest config, ruff linting rules                |
| `requirements.txt`            | Pinned dependency versions                       |
