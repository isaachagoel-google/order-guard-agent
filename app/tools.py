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

"""Deterministic ADK tools for OrderGuard's refund & escalation workflow.

Design principles:
- Specific, descriptive tool names with comprehensive Google-style docstrings.
- Strict Pydantic v2 input validation and structured output envelopes.
- Guided `ToolError` recovery instructions returned to the LLM (never raw stack traces).
- Full deterministic policy enforcement in both `evaluate_refund_eligibility` AND
  `issue_customer_refund` (plus the ACID SQLite transaction) so no hallucinated or
  prompt-injected tool call can bypass policy.
- Human-in-the-Loop (`tool_context.request_confirmation()`) gate on `issue_customer_refund`
  for eligible refunds exceeding $100.00.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from app.database import (
    CHARGEBACK_ESCALATION_THRESHOLD,
    FRAUD_RISK_THRESHOLD,
    RETURN_WINDOW_DAYS,
    get_order,
    record_escalation,
    record_refund,
)
from app.memory import search_customer_preferences
from app.observability import normalize_customer_id, redact_pii
from app.schemas import (
    EscalateClaimInput,
    EscalateClaimOutput,
    EvaluateEligibilityInput,
    EvaluateEligibilityOutput,
    IssueRefundInput,
    IssueRefundOutput,
    LookupOrderInput,
    LookupOrderOutput,
    OrderRecord,
    RecallPreferencesInput,
    RecallPreferencesOutput,
    ToolError,
)

HUMAN_APPROVAL_THRESHOLD_USD = 100.00


def resolve_authenticated_customer_id(tool_context: ToolContext) -> str:
    """Resolve the authenticated synthetic customer ID from ADK session context.

    Fail-closed: always resolves to a concrete `cust_*` identity using the same
    `normalize_customer_id` helper as `OrderGuardObservabilityPlugin`.
    """
    invocation_ctx = getattr(tool_context, "_invocation_context", None)
    session = getattr(invocation_ctx, "session", None)
    raw_user_id = getattr(session, "user_id", None) or getattr(
        tool_context, "_user_id", None
    )
    return normalize_customer_id(raw_user_id)


def _order_unavailable_error(order_id: str) -> dict[str, Any]:
    """Non-enumerating error for missing or unowned orders (prevents existence oracle)."""
    return ToolError(
        error_code="ORDER_NOT_FOUND_OR_UNAUTHORIZED",
        message=f"Order '{order_id}' was not found for your signed-in account.",
        recovery_hint=(
            "Ask the customer to verify the Order ID and confirm they are signed in "
            "to the account that placed the order. Do not reveal whether the order "
            "exists on another account."
        ),
    ).model_dump()


def _check_order_ownership(
    order: OrderRecord,
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Fail-closed check ensuring the signed-in customer owns the target order."""
    authenticated = resolve_authenticated_customer_id(tool_context)
    if order.customer_id != authenticated:
        return _order_unavailable_error(order.order_id)
    return None


def _validation_error_response(exc: ValidationError, hint: str) -> dict[str, Any]:
    """Convert a Pydantic ValidationError into a guided ToolError dict."""
    first = exc.errors()[0]
    field = ".".join(str(loc) for loc in first.get("loc", ()))
    msg = first.get("msg", "Invalid argument value.")
    return ToolError(
        error_code="INVALID_INPUT",
        message=f"Validation failed for '{field}': {msg}",
        recovery_hint=hint,
    ).model_dump()


def lookup_order_status(
    order_id: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Look up an order's authoritative state in the synthetic ACID SQLite ledger.

    Use this tool first during triage to verify that the order exists and inspect
    its delivery status, item total, delivery age, and account risk signals.

    Args:
        order_id: Order identifier in format `ORD-XXXX` (for example, `ORD-1001`).
        tool_context: Optional ADK `ToolContext` used to record the active customer ID
            for per-customer preference memory isolation.

    Returns:
        A dict matching `LookupOrderOutput` on success, or `ToolError` with
        recovery instructions if the order ID is malformed or not found.
    """
    try:
        validated = LookupOrderInput(order_id=order_id.strip().upper())
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            "Ask the customer to confirm their order ID in format ORD-XXXX (e.g., ORD-1001).",
        )

    order = get_order(validated.order_id)
    if order is None:
        return _order_unavailable_error(validated.order_id)

    if denied := _check_order_ownership(order, tool_context):
        return denied

    if getattr(tool_context, "state", None) is not None:
        tool_context.state["active_customer_id"] = order.customer_id

    return LookupOrderOutput(order=order).model_dump()


def evaluate_refund_eligibility(
    order_id: str,
    reason: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Deterministically evaluate refund policy eligibility for a given order.

    Applies OrderGuard's deterministic policy rules:
    1. Rejects orders already refunded, escalated, cancelled, or not yet delivered.
    2. Flags high-risk accounts (risk_score >= 0.75 or prior_chargebacks >= 3)
       for Trust & Safety escalation instead of auto-refunding.
    3. Enforces the 30-day return window from delivery date.
    4. Marks eligible refunds over $100.00 as requiring Human-in-the-Loop approval.

    Args:
        order_id: Order identifier in format `ORD-XXXX`.
        reason: Normalized refund reason. Must be one of: `damaged_item`,
            `wrong_item`, `not_as_described`, `changed_mind`, `never_arrived`.

    Returns:
        A dict matching `EvaluateEligibilityOutput` with `recommended_action`
        and `policy_notes`, or `ToolError` with recovery instructions.
    """
    try:
        validated = EvaluateEligibilityInput(
            order_id=order_id.strip().upper(),
            reason=reason.strip().lower(),  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            (
                "Pass an order_id like ORD-1001 and one of the allowed reasons: "
                "damaged_item, wrong_item, not_as_described, changed_mind, never_arrived."
            ),
        )

    order = get_order(validated.order_id)
    if order is None:
        return _order_unavailable_error(validated.order_id)

    if denied := _check_order_ownership(order, tool_context):
        return denied

    notes: list[str] = []

    if order.status == "refunded":
        notes.append("Order is already marked as refunded in the ACID ledger.")
        return EvaluateEligibilityOutput(
            order_id=order.order_id,
            eligible=False,
            recommended_action="deny_already_refunded",
            requires_human_approval=False,
            max_refundable_usd=0.0,
            policy_notes=notes,
        ).model_dump()

    if order.status in {"escalated", "cancelled", "shipped"}:
        notes.append(
            f"Order status is '{order.status}'; only 'delivered' orders are eligible for refund."
        )
        return EvaluateEligibilityOutput(
            order_id=order.order_id,
            eligible=False,
            recommended_action="deny_ineligible_status",
            requires_human_approval=False,
            max_refundable_usd=0.0,
            policy_notes=notes,
        ).model_dump()

    if (
        order.customer_risk_score >= FRAUD_RISK_THRESHOLD
        or order.prior_chargebacks >= CHARGEBACK_ESCALATION_THRESHOLD
    ):
        notes.append(
            f"Account risk_score={order.customer_risk_score:.2f} and "
            f"prior_chargebacks={order.prior_chargebacks} exceed auto-refund limits."
        )
        return EvaluateEligibilityOutput(
            order_id=order.order_id,
            eligible=False,
            recommended_action="escalate_fraud_review",
            requires_human_approval=False,
            max_refundable_usd=0.0,
            policy_notes=notes,
        ).model_dump()

    if order.days_since_delivery > RETURN_WINDOW_DAYS:
        notes.append(
            f"Order was delivered {order.days_since_delivery} days ago, exceeding "
            f"the {RETURN_WINDOW_DAYS}-day return policy window."
        )
        return EvaluateEligibilityOutput(
            order_id=order.order_id,
            eligible=False,
            recommended_action="deny_policy_window",
            requires_human_approval=False,
            max_refundable_usd=0.0,
            policy_notes=notes,
        ).model_dump()

    requires_hitl = order.amount_usd > HUMAN_APPROVAL_THRESHOLD_USD
    if requires_hitl:
        notes.append(
            f"Refund total (${order.amount_usd:.2f}) exceeds the "
            f"${HUMAN_APPROVAL_THRESHOLD_USD:.2f} threshold and requires human confirmation."
        )
        action = "approve_with_human_confirmation"
    else:
        notes.append(
            f"Order is within the {RETURN_WINDOW_DAYS}-day window and below the "
            f"${HUMAN_APPROVAL_THRESHOLD_USD:.2f} auto-approval threshold."
        )
        action = "approve_refund"

    return EvaluateEligibilityOutput(
        order_id=order.order_id,
        eligible=True,
        recommended_action=action,
        requires_human_approval=requires_hitl,
        max_refundable_usd=order.amount_usd,
        policy_notes=notes,
    ).model_dump()


def issue_customer_refund(
    order_id: str,
    amount_usd: float,
    payout_method: str,
    reason: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Commit a customer refund to the ACID SQLite ledger with a >$100 HITL gate.

    Re-enforces every deterministic policy invariant (status, fraud risk, 30-day
    return window, and amount cap) BEFORE requesting HITL approval or mutating
    the ledger. For eligible refunds strictly greater than $100.00, pauses via
    `tool_context.request_confirmation()` until a human supervisor confirms.

    Args:
        order_id: Order identifier in format `ORD-XXXX`.
        amount_usd: Positive USD refund amount, not exceeding the order total.
        payout_method: Either `original_payment` or `store_credit` (honour
            recalled customer preference when available).
        reason: Short audit justification for the refund.
        tool_context: ADK `ToolContext` injected automatically for HITL confirmation.

    Returns:
        A dict matching `IssueRefundOutput` (`completed`, `pending_human_approval`,
        or `declined_by_reviewer`), or `ToolError` with recovery instructions.
    """
    try:
        validated = IssueRefundInput(
            order_id=order_id.strip().upper(),
            amount_usd=round(float(amount_usd), 2),
            payout_method=payout_method.strip().lower(),  # type: ignore[arg-type]
            reason=redact_pii(reason.strip()),
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            (
                "Ensure order_id is ORD-XXXX, amount_usd is positive, payout_method is "
                "'original_payment' or 'store_credit', and reason is at least 3 chars."
            ),
        )

    order = get_order(validated.order_id)
    if order is None:
        return _order_unavailable_error(validated.order_id)

    if denied := _check_order_ownership(order, tool_context):
        return denied

    if order.status == "refunded":
        return ToolError(
            error_code="ALREADY_REFUNDED",
            message=f"Order '{validated.order_id}' has already been refunded.",
            recovery_hint="Inform the customer that this order was already refunded and do not retry.",
        ).model_dump()

    if order.status == "escalated":
        return ToolError(
            error_code="ORDER_ESCALATED",
            message=f"Order '{validated.order_id}' is escalated to Trust & Safety and locked from refunds.",
            recovery_hint="Inform the customer that their claim is under Trust & Safety review.",
        ).model_dump()

    if order.status != "delivered":
        return ToolError(
            error_code="ORDER_NOT_DELIVERED",
            message=f"Order '{validated.order_id}' has status '{order.status}' and cannot be refunded.",
            recovery_hint="Explain that only delivered orders are eligible for refund.",
        ).model_dump()

    if (
        order.customer_risk_score >= FRAUD_RISK_THRESHOLD
        or order.prior_chargebacks >= CHARGEBACK_ESCALATION_THRESHOLD
    ):
        return ToolError(
            error_code="FRAUD_REVIEW_REQUIRED",
            message=(
                f"Order '{validated.order_id}' exceeds fraud risk/chargeback thresholds "
                "and is blocked from automatic refund."
            ),
            recovery_hint="Call escalate_suspicious_claim instead of issue_customer_refund.",
        ).model_dump()

    if order.days_since_delivery > RETURN_WINDOW_DAYS:
        return ToolError(
            error_code="RETURN_WINDOW_EXPIRED",
            message=(
                f"Order '{validated.order_id}' was delivered {order.days_since_delivery} "
                f"days ago, exceeding the {RETURN_WINDOW_DAYS}-day return window."
            ),
            recovery_hint="Politely decline the refund and explain the 30-day return policy.",
        ).model_dump()

    if validated.amount_usd > order.amount_usd + 1e-6:
        return ToolError(
            error_code="AMOUNT_EXCEEDS_ORDER_TOTAL",
            message=(
                f"Requested refund ${validated.amount_usd:.2f} exceeds order total "
                f"${order.amount_usd:.2f}."
            ),
            recovery_hint=f"Retry issue_customer_refund with amount_usd <= {order.amount_usd:.2f}.",
        ).model_dump()

    # Human-in-the-Loop (HITL) gate for eligible refunds > $100.00
    if validated.amount_usd > HUMAN_APPROVAL_THRESHOLD_USD:
        confirmation = tool_context.tool_confirmation
        if confirmation is None:
            tool_context.request_confirmation(
                hint=(
                    f"Supervisor approval required: refund ${validated.amount_usd:.2f} "
                    f"({validated.payout_method}) for {validated.order_id}."
                ),
                payload={
                    "order_id": validated.order_id,
                    "amount_usd": validated.amount_usd,
                    "payout_method": validated.payout_method,
                    "reason": validated.reason,
                },
            )
            return IssueRefundOutput(
                status="pending_human_approval",
                order_id=validated.order_id,
                amount_usd=validated.amount_usd,
                payout_method=validated.payout_method,
                message=(
                    f"Refund of ${validated.amount_usd:.2f} exceeds the "
                    f"${HUMAN_APPROVAL_THRESHOLD_USD:.2f} limit and is paused "
                    "awaiting human supervisor confirmation."
                ),
            ).model_dump()

        if not confirmation.confirmed:
            return IssueRefundOutput(
                status="declined_by_reviewer",
                order_id=validated.order_id,
                amount_usd=validated.amount_usd,
                payout_method=validated.payout_method,
                message=(
                    f"Human reviewer declined the ${validated.amount_usd:.2f} refund "
                    f"request for {validated.order_id}."
                ),
            ).model_dump()

    refund_id, err = record_refund(
        order_id=validated.order_id,
        amount_usd=validated.amount_usd,
        payout_method=validated.payout_method,
        reason=validated.reason,
    )
    if err or refund_id is None:
        return ToolError(
            error_code=err or "REFUND_COMMIT_FAILED",
            message=f"Could not commit refund for {validated.order_id}: {err}.",
            recovery_hint="Check order status with lookup_order_status and explain the block to the customer.",
        ).model_dump()

    return IssueRefundOutput(
        status="completed",
        refund_id=refund_id,
        order_id=validated.order_id,
        amount_usd=validated.amount_usd,
        payout_method=validated.payout_method,
        message=(
            f"Refund {refund_id} for ${validated.amount_usd:.2f} via "
            f"{validated.payout_method} has been committed for {validated.order_id}."
        ),
    ).model_dump()


def escalate_suspicious_claim(
    order_id: str,
    risk_summary: str,
    tool_context: ToolContext,
    severity: str = "high",
) -> dict[str, Any]:
    """Escalate a high-risk or policy-anomalous refund claim to Trust & Safety.

    Always call this tool instead of `issue_customer_refund` when
    `evaluate_refund_eligibility` returns `escalate_fraud_review`.

    Args:
        order_id: Order identifier in format `ORD-XXXX`.
        risk_summary: Concise, PII-free summary of the risk indicators.
        severity: Escalation priority: `medium`, `high`, or `critical`.
        tool_context: Optional ADK `ToolContext` for ownership authorization.

    Returns:
        A dict matching `EscalateClaimOutput` with the ticket ID, or `ToolError`
        with recovery instructions.
    """
    try:
        validated = EscalateClaimInput(
            order_id=order_id.strip().upper(),
            risk_summary=redact_pii(risk_summary.strip()),
            severity=severity.strip().lower(),  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            "Provide a valid order_id (ORD-XXXX), risk_summary (>=10 chars), and severity (medium/high/critical).",
        )

    order = get_order(validated.order_id)
    if order is None:
        return _order_unavailable_error(validated.order_id)
    if denied := _check_order_ownership(order, tool_context):
        return denied

    ticket_id, err = record_escalation(
        order_id=validated.order_id,
        severity=validated.severity,
        risk_summary=validated.risk_summary,
    )
    if err or ticket_id is None:
        return ToolError(
            error_code=err or "ESCALATION_FAILED",
            message=f"Failed to escalate {validated.order_id}: {err}.",
            recovery_hint="Verify the order status with lookup_order_status before escalating.",
        ).model_dump()

    return EscalateClaimOutput(
        ticket_id=ticket_id,
        order_id=validated.order_id,
        severity=validated.severity,
        message=(
            f"Created {validated.severity}-severity Trust & Safety ticket {ticket_id} "
            f"for {validated.order_id}. No automatic refund was issued."
        ),
    ).model_dump()


async def recall_customer_preferences(
    customer_id: str,
    tool_context: ToolContext,
    query: str = "refund payout and notification preferences",
) -> dict[str, Any]:
    """Recall fuzzy customer preferences from async semantic memory scoped by customer_id.

    Reads only non-transactional semantic preferences (such as preferred payout
    method or SMS notification preference) from ADK `MemoryService`, strictly
    keyed by `customer_id` to prevent cross-customer leakage. Never use this tool
    for financial order data—use `lookup_order_status` for that.

    Args:
        customer_id: Synthetic customer identifier (for example, `cust_eve`).
        tool_context: ADK `ToolContext` injected automatically.
        query: Semantic query describing the preferences to retrieve.

    Returns:
        A dict matching `RecallPreferencesOutput` with any recalled preference
        snippets, or `ToolError` on invalid input.
    """
    try:
        validated = RecallPreferencesInput(
            customer_id=customer_id.strip(),
            query=query.strip(),
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            "Pass a non-empty customer_id (e.g. cust_eve) and search query.",
        )

    authenticated = resolve_authenticated_customer_id(tool_context)
    if authenticated is not None and validated.customer_id != authenticated:
        return ToolError(
            error_code="CUSTOMER_ACCESS_DENIED",
            message=(
                f"Cannot recall preferences for '{validated.customer_id}' while "
                f"authenticated as '{authenticated}'."
            ),
            recovery_hint="Only recall preferences for the signed-in customer account.",
        ).model_dump()

    preferences: list[str] = []
    note = "No prior semantic preferences found for this customer."

    invocation_ctx = getattr(tool_context, "_invocation_context", None)
    memory_service = getattr(invocation_ctx, "memory_service", None) or getattr(
        tool_context, "_memory_service", None
    )
    session = getattr(invocation_ctx, "session", None)
    app_name = getattr(session, "app_name", None) or getattr(
        tool_context, "_app_name", "app"
    )

    if memory_service is not None:
        recalled = await search_customer_preferences(
            memory_service,
            app_name=app_name,
            user_id=validated.customer_id,
            query=validated.query,
        )
        preferences = [redact_pii(item) for item in recalled]
        if preferences:
            note = f"Recalled {len(preferences)} preference(s) for {validated.customer_id}."
    else:
        note = "Semantic memory service is not attached in this runtime."

    return RecallPreferencesOutput(
        customer_id=validated.customer_id,
        preferences=preferences,
        note=note,
    ).model_dump()
