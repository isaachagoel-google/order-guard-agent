# OrderGuard Agent (`order-guard-agent`)

A strictly synthetic, production-patterned **Google ADK** multi-agent system for e-commerce refund triage, Human-in-the-Loop (HITL) payout approval, and fraud escalation. Built on the `agent-starter-pack` / `agents-cli` scaffold with deterministic business logic, strategic model routing, persistent SQLite/Cloud SQL sessions, async semantic preference memory, OpenTelemetry tracing, and Terraform IaC.

> **Synthetic Data Notice**: All orders, customers, policies, and test fixtures in this repository are 100% synthetic toy data. Zero credentials or hardcoded API keys are stored in source control.

---

## Architecture

```mermaid
flowchart LR
    U[Customer Message] --> C["order_guard_agent (Gemini Flash Coordinator)<br/>Greetings, scope filter, history follow-ups"]
    C -->|Off-topic / Chat / Follow-up| O[Single Direct Reply]
    C -->|Order / Refund Claim| T["1. triage_agent (Gemini Flash)<br/>lookup_order_status<br/>evaluate_refund_eligibility<br/>recall_customer_preferences"]
    T -->|triage_summary| R["2. resolution_agent (Gemini Pro)<br/>issue_customer_refund (>$100 HITL)<br/>escalate_suspicious_claim"]
    R -->|resolution_summary| A["3. policy_auditor_agent (Gemini Flash)<br/>Self-eval guardrail & PII check"]
    A --> O

    C -.->|asyncio.create_task<br/>PII-scrubbed| M[(Async Semantic Memory<br/>ADK MemoryService)]
    T <--> DB[(Sync ACID Ledger<br/>SQLite orders/refunds)]
    R <--> DB
```

### Key Architectural Separation
- **Synchronous ACID App DB** (`app/database.py`): SQLite ledger (`orders`, `refunds`, `escalations`) enforcing transactional invariants (no double-refunds, amount caps, escalation locking).
- **Async Semantic User Memory** (`app/memory.py`): Fuzzy customer preferences (e.g., *"prefers store credit + SMS updates"*) are scrubbed via `redact_pii()` and consolidated off the hot path via `asyncio.create_task` into ADK `MemoryService`.

---

## 19-Criterion Rubric Coverage

| Category | Criteria | Implementation |
| :--- | :--- | :--- |
| **1. Tool & Interface Design** | Docstrings, descriptive names, strict Pydantic I/O, guided errors | `app/schemas.py`, `app/tools.py` (`lookup_order_status`, `evaluate_refund_eligibility`, `issue_customer_refund`, `escalate_suspicious_claim`, `recall_customer_preferences`, `TriageHandoff`, `ResolutionHandoff`, `ToolError` with `recovery_hint`) |
| **2. Context & Memory** | System constitution, history compaction, persistent sessions, async memory | `CONSTITUTION_PREAMBLE` + `EventsCompactionConfig` in `app/agent.py`; `DatabaseSessionService` (SQLite locally, `SESSION_SERVICE_URI` / `VertexAiSessionService` in prod) + `shared://memory` in `app/app_utils/services.py`; customer-isolated `consolidate_preferences_async` in `app/memory.py` |
| **3. Orchestration & Logic** | Multi-agent pattern, model routing, guardrails/self-eval, HITL hook | Coordinator (`order_guard_agent`, Flash) → `SequentialAgent` (`triage_agent` Flash → `resolution_agent` Pro → `policy_auditor_agent` Flash) with Pydantic `output_schema`, `OrderGuardObservabilityPlugin` guardrails, `tool_context.request_confirmation()` + `ResumabilityConfig(is_resumable=True)` for refunds > \$100 |
| **4. Observability & Tracing** | Structured JSON logs, intent vs. outcome, OpenTelemetry, PII redaction | `app/observability.py` (`JsonFormatter`, `before_tool_callback` / `after_tool_callback` + latency, OTel spans + FastAPI `OTEL_TO_CLOUD`, Luhn-validated `redact_pii` + optional Cloud DLP hook) |
| **5. Infrastructure & CI/CD** | Golden-dataset evals, Terraform IaC, Secret Manager | `tests/unit/test_order_guard.py`, `tests/eval/datasets/golden_dataset.json`, `tests/eval/test_golden_eval.py` (incl. in-process ADK `Runner` test), `deployment/terraform/`, `.github/workflows/pr_checks.yaml`, `app/secrets.py` |

---

## Repository Layout

```text
order-guard-agent/
├── app/
│   ├── agent.py              # Coordinator + 3-stage SequentialAgent, App compaction & resumability
│   ├── schemas.py            # Strict Pydantic v2 tool I/O, ToolError, and agent handoff schemas
│   ├── tools.py              # Deterministic refund/escalation tools + >$100 HITL confirmation gate
│   ├── database.py           # Sync ACID SQLite ledger (WAL, BEGIN IMMEDIATE, policy invariants)
│   ├── memory.py             # Off-hot-path async preference consolidation (PII-scrubbed)
│   ├── observability.py      # Structured JSON logs, Luhn PII redaction, OTel spans, ADK plugin
│   ├── secrets.py            # Google Cloud Secret Manager helper with local .env fallback
│   ├── fast_api_app.py       # FastAPI + ADK Web UI + A2A server wiring
│   └── app_utils/services.py # Shared session (SQLite/Cloud SQL/Vertex), artifact, & memory services
├── tests/
│   ├── unit/                 # Unit tests for tools, ACID invariants, HITL, PII, memory, plugin
│   └── eval/                 # Golden dataset, in-process ADK Runner eval, and agents-cli eval config
├── deployment/terraform/     # agent-starter-pack Terraform IaC (single-project & CI/CD)
└── .github/workflows/        # Automated PR checks, staging, and production deployment pipelines
```

---

## Quick Start (Local with `GEMINI_API_KEY`)

1. **Install dependencies** (requires Python 3.11–3.13 and `uv`):
   ```bash
   uv sync --frozen
   ```

2. **Configure `.env`** (gitignored):
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=<your-api-key>
   ```

3. **Run unit tests & golden-dataset eval suite**:
   ```bash
   uv run pytest tests/unit tests/eval/test_golden_eval.py -v
   ```

4. **Run interactively with ADK Web UI / CLI**:
   ```bash
   # Recommended: starts FastAPI + ADK Dev UI with shared SQLite sessions & MemoryService
   .venv/bin/uvicorn app.fast_api_app:app --reload --port 8000
   # Open http://localhost:8000/dev-ui/ and select "app"

   # Or terminal CLI:
   .venv/bin/adk run app
   ```

### Synthetic Seed Orders & Account Authorization
Every tool validates order ownership against the signed-in session `userId` (ADK Dev UI's default `userId=user` maps to `cust_alice`, configurable via `ORDER_GUARD_DEFAULT_CUSTOMER_ID`; switch customers in the Dev UI URL with `?app=app&userId=cust_bob`, `cust_carol`, `cust_dave`, or `cust_eve`):

- `ORD-1001` (`cust_alice`, \$45.00, delivered 5d ago) — eligible auto-refund
- `ORD-1002` (`cust_bob`, \$249.99, delivered 3d ago) — eligible, triggers **>\$100 HITL approval**
- `ORD-1003` (`cust_carol`, \$79.50, delivered 45d ago) — denied (exceeds 30-day return window)
- `ORD-1004` (`cust_dave`, \$185.00, risk 0.92, 4 chargebacks) — escalated to Trust & Safety
- `ORD-1005` (`cust_alice`, \$32.00, already refunded) — blocked by ACID double-refund guard
- `ORD-1006` (`cust_eve`, \$68.00, delivered 4d ago) — demonstrates semantic memory preference override (`store_credit`)

---

## GCP Deployment & Terraform IaC

This repository includes `agent-starter-pack` / `agents-cli` Terraform modules under `deployment/terraform/` (`single-project` and `cicd`) and GitHub Actions workflows under `.github/workflows/`:

```bash
# Provision single-project GCP infrastructure (Cloud Run, Telemetry, IAM, Storage)
agents-cli infra single-project

# Or set up full CI/CD with Workload Identity Federation
agents-cli infra cicd

# Deploy to Cloud Run
agents-cli deploy
```

In production, set `USE_SECRET_MANAGER=true` and `GOOGLE_CLOUD_PROJECT=<project-id>` so `app/secrets.py` loads secrets from Google Cloud Secret Manager, and optionally set `SESSION_SERVICE_URI` (Cloud SQL) and `ENABLE_CLOUD_DLP=true`.
