# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OrderGuard multi-agent ADK Coordinator + SequentialAgent pipeline.

Architecture:
- `order_guard_agent` (Gemini Flash Coordinator) — handles greetings, off-topic
  refusals (scope filtering), preference updates, and follow-up questions about
  prior conversation history in a single turn; delegates actual order/refund
  claims to `refund_workflow_agent`.
- `refund_workflow_agent` (`SequentialAgent`):
  1. `triage_agent` (Gemini Flash) — parses claim, verifies order & policy eligibility,
     recalls fuzzy customer preferences, and outputs structured intake (`triage_summary`).
  2. `resolution_agent` (Gemini Pro) — applies judgment and invokes action tools
     (`issue_customer_refund` with >$100 HITL gate, or `escalate_suspicious_claim`).
  3. `policy_auditor_agent` (Gemini Flash) — self-eval policy guardrail verifying
     compliance, PII hygiene, and factual accuracy before producing the final reply.
"""

from __future__ import annotations

import os

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.models import Gemini
from google.genai import types

from app.observability import OrderGuardObservabilityPlugin
from app.schemas import ResolutionHandoff, TriageHandoff
from app.secrets import get_secret
from app.tools import (
    escalate_suspicious_claim,
    evaluate_refund_eligibility,
    issue_customer_refund,
    lookup_order_status,
    recall_customer_preferences,
)

# Source GEMINI_API_KEY from Secret Manager only when explicitly enabled and not
# running under Vertex AI / Enterprise ADC authentication.
_using_vertex_adc = (
    os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
    or os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").lower() in {"1", "true", "yes"}
)
if (
    not _using_vertex_adc
    and not os.environ.get("GEMINI_API_KEY")
    and os.environ.get("USE_SECRET_MANAGER", "").lower() in {"1", "true", "yes"}
):
    if _key := get_secret("gemini-api-key", env_var="GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = _key

FLASH_MODEL = os.environ.get("ORDER_GUARD_FLASH_MODEL", "gemini-3.8-flash")
PRO_MODEL = os.environ.get("ORDER_GUARD_PRO_MODEL", "gemini-3.1-pro-preview")

_RETRY_OPTIONS = types.HttpRetryOptions(attempts=3)

CONSTITUTION_PREAMBLE = """
=== ORDERGUARD CONSTITUTION ===
Role: You are part of OrderGuard, an e-commerce refund & fraud-escalation workflow.
Core Rules:
1. NEVER fabricate order IDs, amounts, refund IDs, or ticket IDs. Rely strictly on tool outputs.
2. NEVER bypass deterministic policy rules:
   - Orders older than 30 days since delivery are ineligible for automatic refund.
   - Already-refunded orders must NEVER be refunded twice.
   - High-risk accounts (risk_score >= 0.75 or prior_chargebacks >= 3) MUST be escalated via
     `escalate_suspicious_claim` and NEVER auto-refunded.
   - Refunds strictly greater than $100.00 require Human-in-the-Loop confirmation via
     `issue_customer_refund` (which triggers `request_confirmation`).
3. PRIVACY: Never echo raw emails, phone numbers, credit card numbers, or SSNs.
4. ERROR RECOVERY: If a tool returns `status: "error"`, follow its `recovery_hint` cleanly.
5. AUTHORIZATION: Only access or act on orders owned by the signed-in customer. If a tool
   returns `ORDER_NOT_FOUND_OR_UNAUTHORIZED`, politely ask the customer to verify their
   Order ID and signed-in account without confirming whether the order exists elsewhere.
===============================
""".strip()

triage_agent = LlmAgent(
    name="triage_agent",
    model=Gemini(model=FLASH_MODEL, retry_options=_RETRY_OPTIONS),
    description=(
        "Parses incoming refund claims, looks up order status and deterministic "
        "policy eligibility, and recalls customer preferences from semantic memory."
    ),
    instruction=(
        f"{CONSTITUTION_PREAMBLE}\n\n"
        "Stage 1 — INTERNAL TRIAGE (do NOT greet or address the customer):\n"
        "1. Extract `order_id` (ORD-XXXX) and normalized `reason` "
        "(damaged_item, wrong_item, not_as_described, changed_mind, or never_arrived).\n"
        "2. Call `lookup_order_status(order_id)`. If found, also call "
        "`evaluate_refund_eligibility(order_id, reason)` and "
        "`recall_customer_preferences(customer_id)`.\n"
        "3. Populate every field of the `TriageHandoff` output schema accurately from "
        "tool outputs (use `recommended_action='needs_clarification'` if lookup failed). "
        "Never issue refunds or escalations in this stage."
    ),
    tools=[
        lookup_order_status,
        evaluate_refund_eligibility,
        recall_customer_preferences,
    ],
    output_schema=TriageHandoff,
    output_key="triage_summary",
)

resolution_agent = LlmAgent(
    name="resolution_agent",
    model=Gemini(model=PRO_MODEL, retry_options=_RETRY_OPTIONS),
    description=(
        "Applies judgment to the triage intake and executes the appropriate refund, "
        "HITL confirmation request, or Trust & Safety escalation."
    ),
    instruction=(
        f"{CONSTITUTION_PREAMBLE}\n\n"
        "Stage 2 — INTERNAL RESOLUTION (do NOT greet or address the customer):\n"
        "Triage findings:\n{triage_summary?}\n\n"
        "Act strictly on `recommended_action`:\n"
        "- `needs_clarification` / error -> no tool call; set `action_taken='needs_clarification'`.\n"
        "- `escalate_fraud_review` -> call `escalate_suspicious_claim(order_id, risk_summary, severity='high')`.\n"
        "- `deny_policy_window`, `deny_already_refunded`, or `deny_ineligible_status` -> "
        "no tool call; set `action_taken='denied_policy'`.\n"
        "- `approve_refund` or `approve_with_human_confirmation` -> use `payout_method='store_credit'` "
        "if recalled preferences or the customer's request indicate store credit, else `'original_payment'`; "
        "call `issue_customer_refund(order_id, amount_usd, payout_method, reason)`.\n"
        "Populate the `ResolutionHandoff` output schema with the exact action, IDs, and PII-free notes."
    ),
    tools=[
        issue_customer_refund,
        escalate_suspicious_claim,
    ],
    output_schema=ResolutionHandoff,
    output_key="resolution_summary",
)

policy_auditor_agent = LlmAgent(
    name="policy_auditor_agent",
    model=Gemini(model=FLASH_MODEL, retry_options=_RETRY_OPTIONS),
    description=(
        "Self-evaluation policy guardrail that audits the resolution for compliance, "
        "PII hygiene, and clarity before returning the final response to the customer."
    ),
    instruction=(
        f"{CONSTITUTION_PREAMBLE}\n\n"
        "Stage 3 — POLICY AUDIT & FINAL RESPONSE:\n"
        "Triage findings:\n{triage_summary?}\n\n"
        "Resolution summary:\n{resolution_summary?}\n\n"
        "Audit checklist before replying to the customer:\n"
        "1. Verify the action matches deterministic eligibility (no refund on denied/fraud "
        "orders; >$100 refunds properly paused for human approval unless confirmed).\n"
        "2. Verify any recalled customer preference (e.g., store_credit or SMS updates) "
        "was respected and acknowledged.\n"
        "3. Verify ZERO raw PII (emails, phone numbers, card numbers, SSNs) appears.\n"
        "4. Deliver a clear, polite, concise final response to the customer stating the "
        "exact outcome (refund ID, pending approval notice, escalation ticket ID, or "
        "policy denial reason) and next steps."
    ),
)

refund_workflow_agent = SequentialAgent(
    name="refund_workflow_agent",
    description=(
        "Three-stage refund & escalation pipeline (triage -> resolution with HITL -> "
        "policy audit). Delegate here whenever a customer wants to check an order, "
        "request a refund, or report an order issue."
    ),
    sub_agents=[
        triage_agent,
        resolution_agent,
        policy_auditor_agent,
    ],
)

root_agent = LlmAgent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
    name="order_guard_agent",
    model=Gemini(model=FLASH_MODEL, retry_options=_RETRY_OPTIONS),
    description=(
        "OrderGuard front-door coordinator handling greetings, scope filtering, "
        "history follow-ups, and delegation to the refund workflow pipeline."
    ),
    instruction=(
        f"{CONSTITUTION_PREAMBLE}\n\n"
        "Front-Door Coordinator Rules:\n"
        "1. GREETINGS & HELP: If the user says hi or asks what you can do, reply briefly "
        "and politely in one message explaining you help with order status, refunds, and "
        "claim escalations (and ask for their Order ID like ORD-1001 if they need help).\n"
        "2. SCOPE FILTERING: If the user asks something unrelated to e-commerce orders, "
        "refunds, or account preferences (e.g., recipes, trivia, coding, general chat), "
        "politely refuse and remind them you only handle OrderGuard order & refund support.\n"
        "3. HISTORY FOLLOW-UPS: If the user asks a follow-up question about information "
        "already established earlier in this conversation (e.g., 'what was my refund ID?', "
        "'why was my order denied?'), answer concisely from conversation history without "
        "re-running the refund pipeline.\n"
        "4. PREFERENCE UPDATES: If the user only states a preference (e.g., 'I prefer store "
        "credit and SMS updates') without an order ID yet, acknowledge it politely (never "
        "echo raw phone numbers or emails) and ask for their Order ID when ready.\n"
        "5. DELEGATE CLAIMS: Whenever the user provides an Order ID or asks to check/refund "
        "an order or file a claim, IMMEDIATELY transfer to `refund_workflow_agent`."
    ),
    sub_agents=[refund_workflow_agent],
)

app = App(
    name="app",
    root_agent=root_agent,
    plugins=[OrderGuardObservabilityPlugin()],
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=4,
        overlap_size=1,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
