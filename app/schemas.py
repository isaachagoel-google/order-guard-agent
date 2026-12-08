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

"""Strict Pydantic v2 input/output schemas for OrderGuard tools and agents.

All tool boundaries validate inputs and return structured envelopes (including
guided `ToolError` recovery hints) so the LLM never sees raw stack traces.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolError(BaseModel):
    """Guided error envelope returned to the model with actionable recovery steps."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        ...,
        description="Machine-readable error category (e.g. ORDER_NOT_FOUND, INVALID_INPUT).",
    )
    message: str = Field(
        ...,
        description="Human-readable explanation of what went wrong.",
    )
    recovery_hint: str = Field(
        ...,
        description="Concrete next step the agent should take to recover.",
    )


class OrderRecord(BaseModel):
    """Synthetic e-commerce order snapshot from the ACID SQLite ledger."""

    order_id: str
    customer_id: str
    item_name: str
    amount_usd: float = Field(..., ge=0.0)
    currency: str = "USD"
    status: Literal["delivered", "shipped", "refunded", "escalated", "cancelled"]
    days_since_delivery: int = Field(..., ge=0)
    customer_risk_score: float = Field(..., ge=0.0, le=1.0)
    prior_chargebacks: int = Field(..., ge=0)


class LookupOrderInput(BaseModel):
    """Validated input for `lookup_order_status`."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        ...,
        min_length=4,
        max_length=32,
        pattern=r"^ORD-\d{4,}$",
        description="Order identifier in format ORD-XXXX (e.g. ORD-1001).",
    )


class LookupOrderOutput(BaseModel):
    """Structured output for `lookup_order_status`."""

    status: Literal["ok"] = "ok"
    order: OrderRecord


class EvaluateEligibilityInput(BaseModel):
    """Validated input for `evaluate_refund_eligibility`."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{4,}$",
        description="Order identifier in format ORD-XXXX.",
    )
    reason: Literal[
        "damaged_item",
        "wrong_item",
        "not_as_described",
        "changed_mind",
        "never_arrived",
    ] = Field(..., description="Normalized customer refund reason.")


class EvaluateEligibilityOutput(BaseModel):
    """Deterministic policy decision for a refund request."""

    status: Literal["ok"] = "ok"
    order_id: str
    eligible: bool
    recommended_action: Literal[
        "approve_refund",
        "approve_with_human_confirmation",
        "deny_policy_window",
        "deny_already_refunded",
        "deny_ineligible_status",
        "escalate_fraud_review",
    ]
    requires_human_approval: bool
    max_refundable_usd: float = Field(..., ge=0.0)
    policy_notes: list[str] = Field(default_factory=list)


class IssueRefundInput(BaseModel):
    """Validated input for `issue_customer_refund`."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{4,}$",
        description="Order identifier in format ORD-XXXX.",
    )
    amount_usd: float = Field(
        ...,
        gt=0.0,
        le=10000.0,
        description="Refund amount in USD; must not exceed the order total.",
    )
    payout_method: Literal["original_payment", "store_credit"] = Field(
        default="original_payment",
        description="Refund destination; use store_credit if the customer prefers it.",
    )
    reason: str = Field(
        ...,
        min_length=3,
        max_length=256,
        description="Short audit reason for issuing the refund.",
    )


class IssueRefundOutput(BaseModel):
    """Outcome of `issue_customer_refund`, including HITL confirmation states."""

    status: Literal[
        "completed",
        "pending_human_approval",
        "declined_by_reviewer",
    ]
    refund_id: str | None = None
    order_id: str
    amount_usd: float
    payout_method: Literal["original_payment", "store_credit"]
    message: str


class EscalateClaimInput(BaseModel):
    """Validated input for `escalate_suspicious_claim`."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{4,}$",
        description="Order identifier in format ORD-XXXX.",
    )
    risk_summary: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Concise, PII-free summary of fraud/policy anomalies.",
    )
    severity: Literal["medium", "high", "critical"] = Field(
        default="high",
        description="Escalation severity for the Trust & Safety queue.",
    )


class EscalateClaimOutput(BaseModel):
    """Confirmation of a claim escalation ticket."""

    status: Literal["escalated"] = "escalated"
    ticket_id: str
    order_id: str
    severity: Literal["medium", "high", "critical"]
    message: str


class RecallPreferencesInput(BaseModel):
    """Validated input for `recall_customer_preferences`."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Synthetic customer identifier (e.g. cust_eve).",
    )
    query: str = Field(
        default="refund payout and notification preferences",
        min_length=3,
        max_length=200,
        description="Semantic query for customer preference memory.",
    )


class RecallPreferencesOutput(BaseModel):
    """Recalled fuzzy preferences from async semantic memory."""

    status: Literal["ok"] = "ok"
    customer_id: str
    preferences: list[str] = Field(default_factory=list)
    note: str = ""


class TriageHandoff(BaseModel):
    """Structured output schema passed from `triage_agent` to `resolution_agent`."""

    order_id: str | None = Field(default=None, description="Parsed order ID (ORD-XXXX).")
    customer_id: str | None = Field(default=None, description="Synthetic customer ID.")
    item_name: str | None = Field(default=None, description="Order item name.")
    amount_usd: float | None = Field(default=None, ge=0.0, description="Order amount in USD.")
    reason: str | None = Field(default=None, description="Normalized refund reason.")
    eligible: bool = Field(default=False, description="Whether the order is refund-eligible.")
    recommended_action: Literal[
        "approve_refund",
        "approve_with_human_confirmation",
        "deny_policy_window",
        "deny_already_refunded",
        "deny_ineligible_status",
        "escalate_fraud_review",
        "needs_clarification",
    ] = Field(..., description="Deterministic policy recommendation or clarification flag.")
    requires_human_approval: bool = Field(
        default=False,
        description="True when refund exceeds $100.00 HITL threshold.",
    )
    recalled_preferences: list[str] = Field(
        default_factory=list,
        description="PII-scrubbed customer preferences from semantic memory.",
    )
    error_code: str | None = Field(default=None, description="ToolError code if lookup failed.")
    recovery_hint: str | None = Field(
        default=None,
        description="Recovery instruction from ToolError if lookup failed.",
    )


class ResolutionHandoff(BaseModel):
    """Structured output schema passed from `resolution_agent` to `policy_auditor_agent`."""

    order_id: str | None = Field(default=None, description="Target order ID.")
    action_taken: Literal[
        "refund_completed",
        "pending_human_approval",
        "declined_by_reviewer",
        "escalated_fraud_review",
        "denied_policy",
        "needs_clarification",
    ] = Field(..., description="Exact resolution action executed.")
    amount_usd: float | None = Field(default=None, ge=0.0)
    payout_method: Literal["original_payment", "store_credit"] | None = None
    refund_id: str | None = Field(default=None, description="Committed REF-... ID if refunded.")
    ticket_id: str | None = Field(default=None, description="Committed ESC-... ID if escalated.")
    customer_preferences_applied: list[str] = Field(default_factory=list)
    notes: str = Field(..., description="Concise, PII-free summary for the policy auditor.")
