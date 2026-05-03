# Enterprise AI Platform — Customer Support Intelligence

A production-grade codebase demonstrating end-to-end AI platform engineering across 7 tracks:

1. **GenAI & Multi-Agent Architecture** — Retriever, Reasoning, Validation, and Router agents
2. **RAG Pipeline Engineering** — Document ingestion, chunking, embedding, retrieval
3. **Data Engineering & Lakehouse** — PySpark ETL pipelines with medallion architecture
4. **Intelligent Document Processing** — Ticket classification and entity extraction
5. **LLMOps / MLOps / Observability** — Prompt versioning, evaluation, monitoring
6. **Security & Governance** — Prompt injection guards, RBAC, audit logging
7. **Reporting & Insights** — Metrics collection for dashboards

## Domain: Customer Support Ticket Processing

Simulated data flows through:
- **Bronze**: Raw ticket ingestion (JSON/CSV)
- **Silver**: Cleaned, validated, enriched tickets
- **Gold**: Aggregated metrics, AI-ready datasets

Multi-agent system processes tickets:
- **Router Agent**: Classifies and routes tickets
- **Retriever Agent**: Finds relevant knowledge base articles
- **Reasoning Agent**: Generates draft responses
- **Validation Agent**: Checks response quality and safety

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run data simulation
python src/data_engineering/simulate_data.py

# Run Spark ingestion pipeline
python src/data_engineering/spark_ingestion.py

# Run Great Expectations validation
python src/data_quality/run_validations.py

# Run multi-agent pipeline
python src/agents/orchestrator.py

# Run tests
pytest tests/ -v

# Run CI checks
python ci/run_checks.py
```

## Project Structure

```
├── config/                     # Configuration files
│   ├── pipeline_config.yaml    # Pipeline settings
│   ├── agent_config.yaml       # Agent definitions
│   ├── prompts/                # Versioned prompts
│   └── great_expectations/     # GE configuration
├── src/
│   ├── data_engineering/       # Track 3: Spark pipelines
│   ├── data_quality/           # Track 3/5: Great Expectations
│   ├── agents/                 # Track 1: Multi-agent system
│   ├── rag/                    # Track 2: RAG pipeline
│   ├── document_processing/    # Track 4: IDP
│   ├── llmops/                 # Track 5: LLMOps
│   ├── security/               # Track 6: Security
│   └── reporting/              # Track 7: Metrics
├── tests/                      # Test suite
├── ci/                         # CI/CD pipeline
└── data/                       # Simulated data (generated)
```
