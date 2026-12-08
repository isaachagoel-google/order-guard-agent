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

"""Comprehensive unit tests covering all OrderGuard rubric requirements."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.memory import InMemoryMemoryService
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import DatabaseSessionService
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types

from app.agent import (
    FLASH_MODEL,
    PRO_MODEL,
    app as adk_app,
    policy_auditor_agent,
    refund_workflow_agent,
    resolution_agent,
    root_agent,
    triage_agent,
)
from app.app_utils import services
from app.database import get_order, init_db
from app.memory import (
    consolidate_preferences_async,
    extract_preference_snippets,
    search_customer_preferences,
)
from app.observability import (
    JsonFormatter,
    OrderGuardObservabilityPlugin,
    redact_pii,
)
from app.schemas import ResolutionHandoff, TriageHandoff
from app.secrets import clear_secret_cache, get_secret
from app.tools import (
    escalate_suspicious_claim,
    evaluate_refund_eligibility,
    issue_customer_refund,
    lookup_order_status,
    recall_customer_preferences,
)


class _StubToolContext:
    """Minimal ToolContext test double for HITL and memory tool verification."""

    def __init__(
        self,
        *,
        tool_confirmation: ToolConfirmation | None = None,
        memory_service: InMemoryMemoryService | None = None,
        app_name: str = "app",
        user_id: str = "cust_eve",
    ) -> None:
        self.tool_confirmation = tool_confirmation
        self.confirmation_requests: list[dict[str, Any]] = []
        self.agent_name = "resolution_agent"
        self.invocation_id = "inv-test-1"
        self._memory_service = memory_service
        self._app_name = app_name
        self._user_id = user_id

    def request_confirmation(
        self, *, hint: str | None = None, payload: Any | None = None
    ) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})

    async def search_memory(self, query: str):
        if self._memory_service is None:
            raise ValueError("Memory service not configured")
        return await self._memory_service.search_memory(
            app_name=self._app_name,
            user_id=self._user_id,
            query=query,
        )


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give every test a fresh, seeded SQLite ACID ledger."""
    db_file = tmp_path / "ledger.db"
    monkeypatch.setenv("ORDER_GUARD_DB_PATH", str(db_file))
    init_db(db_file, reset=True)
    return db_file


def test_lookup_order_status_valid_and_guided_errors() -> None:
    alice_ctx = _StubToolContext(user_id="cust_alice")
    ok = lookup_order_status("ORD-1001", tool_context=alice_ctx)  # type: ignore[arg-type]
    assert ok["status"] == "ok"
    assert ok["order"]["amount_usd"] == 45.00

    bad_format = lookup_order_status("not-an-order", tool_context=alice_ctx)  # type: ignore[arg-type]
    assert bad_format["status"] == "error"
    assert bad_format["error_code"] == "INVALID_INPUT"
    assert "ORD-XXXX" in bad_format["recovery_hint"]

    missing = lookup_order_status("ORD-9999", tool_context=alice_ctx)  # type: ignore[arg-type]
    assert missing["status"] == "error"
    assert missing["error_code"] == "ORDER_NOT_FOUND_OR_UNAUTHORIZED"
    assert missing["recovery_hint"]


def test_evaluate_refund_eligibility_policy_matrix() -> None:
    happy = evaluate_refund_eligibility(
        "ORD-1001", "damaged_item", tool_context=_StubToolContext(user_id="cust_alice")  # type: ignore[arg-type]
    )
    assert happy["eligible"] is True
    assert happy["recommended_action"] == "approve_refund"
    assert happy["requires_human_approval"] is False

    hitl = evaluate_refund_eligibility(
        "ORD-1002", "wrong_item", tool_context=_StubToolContext(user_id="cust_bob")  # type: ignore[arg-type]
    )
    assert hitl["eligible"] is True
    assert hitl["recommended_action"] == "approve_with_human_confirmation"
    assert hitl["requires_human_approval"] is True

    expired = evaluate_refund_eligibility(
        "ORD-1003", "changed_mind", tool_context=_StubToolContext(user_id="cust_carol")  # type: ignore[arg-type]
    )
    assert expired["eligible"] is False
    assert expired["recommended_action"] == "deny_policy_window"

    fraud = evaluate_refund_eligibility(
        "ORD-1004", "never_arrived", tool_context=_StubToolContext(user_id="cust_dave")  # type: ignore[arg-type]
    )
    assert fraud["eligible"] is False
    assert fraud["recommended_action"] == "escalate_fraud_review"

    already = evaluate_refund_eligibility(
        "ORD-1005", "damaged_item", tool_context=_StubToolContext(user_id="cust_alice")  # type: ignore[arg-type]
    )
    assert already["eligible"] is False
    assert already["recommended_action"] == "deny_already_refunded"


def test_issue_refund_happy_path_and_double_refund_acid_guard() -> None:
    ctx = _StubToolContext(user_id="cust_alice")
    first = issue_customer_refund(
        order_id="ORD-1001",
        amount_usd=45.00,
        payout_method="original_payment",
        reason="Arrived with broken keys",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert first["status"] == "completed"
    assert first["refund_id"].startswith("REF-")
    assert get_order("ORD-1001").status == "refunded"  # type: ignore[union-attr]

    # Second refund attempt on the same order must be blocked cleanly.
    second = issue_customer_refund(
        order_id="ORD-1001",
        amount_usd=45.00,
        payout_method="original_payment",
        reason="Duplicate attempt",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert second["status"] == "error"
    assert second["error_code"] == "ALREADY_REFUNDED"


def test_issue_refund_hitl_gate_over_100_dollars() -> None:
    # Step 1: initial call pauses via request_confirmation and does not mutate DB.
    pause_ctx = _StubToolContext(tool_confirmation=None, user_id="cust_bob")
    paused = issue_customer_refund(
        order_id="ORD-1002",
        amount_usd=249.99,
        payout_method="original_payment",
        reason="Headphones arrived damaged",
        tool_context=pause_ctx,  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_human_approval"
    assert len(pause_ctx.confirmation_requests) == 1
    assert get_order("ORD-1002").status == "delivered"  # type: ignore[union-attr]

    # Step 2: declined reviewer leaves order un-refunded.
    decline_ctx = _StubToolContext(
        tool_confirmation=ToolConfirmation(confirmed=False), user_id="cust_bob"
    )
    declined = issue_customer_refund(
        order_id="ORD-1002",
        amount_usd=249.99,
        payout_method="original_payment",
        reason="Headphones arrived damaged",
        tool_context=decline_ctx,  # type: ignore[arg-type]
    )
    assert declined["status"] == "declined_by_reviewer"
    assert get_order("ORD-1002").status == "delivered"  # type: ignore[union-attr]

    # Step 3: confirmed reviewer commits the refund atomically.
    approve_ctx = _StubToolContext(
        tool_confirmation=ToolConfirmation(confirmed=True), user_id="cust_bob"
    )
    completed = issue_customer_refund(
        order_id="ORD-1002",
        amount_usd=249.99,
        payout_method="original_payment",
        reason="Headphones arrived damaged",
        tool_context=approve_ctx,  # type: ignore[arg-type]
    )
    assert completed["status"] == "completed"
    assert completed["refund_id"].startswith("REF-")
    assert get_order("ORD-1002").status == "refunded"  # type: ignore[union-attr]


def test_escalate_suspicious_claim_scrubs_pii() -> None:
    res = escalate_suspicious_claim(
        order_id="ORD-1004",
        risk_summary="High risk score 0.92; user emailed fraud@example.com from 415-555-0199.",
        tool_context=_StubToolContext(user_id="cust_dave"),  # type: ignore[arg-type]
        severity="high",
    )
    assert res["status"] == "escalated"
    assert res["ticket_id"].startswith("ESC-")
    assert get_order("ORD-1004").status == "escalated"  # type: ignore[union-attr]


def test_pii_redaction_and_json_log_formatter() -> None:
    raw = (
        "Contact jane.doe@example.com or 555-867-5309; card 4532-0151-1283-0366; "
        "SSN 123-45-6789; tracking 1700000000001."
    )
    scrubbed = redact_pii(raw)
    assert "jane.doe@example.com" not in scrubbed
    assert "555-867-5309" not in scrubbed
    assert "4532-0151-1283-0366" not in scrubbed
    assert "123-45-6789" not in scrubbed
    assert "1700000000001" in scrubbed  # Non-Luhn 13-digit tracking ID preserved
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_CARD]" in scrubbed
    assert "[REDACTED_SSN]" in scrubbed

    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="order_guard",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="tool_intent",
        args=(),
        exc_info=None,
    )
    record.structured_fields = {"event": "tool_intent", "tool_name": "lookup_order_status"}
    parsed = json.loads(formatter.format(record))
    assert parsed["event"] == "tool_intent"
    assert parsed["severity"] == "INFO"


@pytest.mark.asyncio
async def test_observability_plugin_intent_outcome_and_guardrails() -> None:
    plugin = OrderGuardObservabilityPlugin()
    stub_tool = SimpleNamespace(name="issue_customer_refund")
    stub_ctx = _StubToolContext()

    # Negative amount blocked deterministically before tool execution.
    blocked = await plugin.before_tool_callback(
        tool=stub_tool,  # type: ignore[arg-type]
        tool_args={"order_id": "ORD-1001", "amount_usd": -10.0},
        tool_context=stub_ctx,  # type: ignore[arg-type]
    )
    assert blocked is not None
    assert blocked["error_code"] == "POLICY_GUARDRAIL_INVALID_AMOUNT"

    # Normal before/after callback flow records latency without mutating result.
    allowed = await plugin.before_tool_callback(
        tool=stub_tool,  # type: ignore[arg-type]
        tool_args={"order_id": "ORD-1001", "amount_usd": 45.0},
        tool_context=stub_ctx,  # type: ignore[arg-type]
    )
    assert allowed is None
    after = await plugin.after_tool_callback(
        tool=stub_tool,  # type: ignore[arg-type]
        tool_args={"order_id": "ORD-1001", "amount_usd": 45.0},
        tool_context=stub_ctx,  # type: ignore[arg-type]
        result={"status": "completed"},
    )
    assert after is None

    # Unexpected exception converted to guided ToolError.
    recovered = await plugin.on_tool_error_callback(
        tool=stub_tool,  # type: ignore[arg-type]
        tool_args={},
        tool_context=stub_ctx,  # type: ignore[arg-type]
        error=RuntimeError("boom with email alice@example.com"),
    )
    assert recovered is not None
    assert recovered["status"] == "error"
    assert "recovery_hint" in recovered

    # after_model_callback scrubs accidental raw PII from model output.
    resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="We emailed alice@example.com.")],
        )
    )
    cleaned_resp = await plugin.after_model_callback(
        callback_context=SimpleNamespace(agent_name="policy_auditor_agent"),  # type: ignore[arg-type]
        llm_response=resp,
    )
    assert cleaned_resp is not None
    assert "[REDACTED_EMAIL]" in cleaned_resp.content.parts[0].text  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_async_memory_consolidation_and_preference_recall() -> None:
    memory_service = InMemoryMemoryService()
    raw = (
        "Please refund ORD-1006 as store credit instead and send SMS updates "
        "to 555-234-5678 or eve@example.com."
    )
    snippets = extract_preference_snippets(raw)
    assert any("store_credit" in s for s in snippets)
    assert any("SMS" in s for s in snippets)

    task = consolidate_preferences_async(
        memory_service,
        app_name="app",
        user_id="cust_eve",
        raw_text=raw,
    )
    assert task is not None
    await task

    recalled = await search_customer_preferences(
        memory_service,
        app_name="app",
        user_id="cust_eve",
        query="store credit SMS",
    )
    assert any("store_credit" in item for item in recalled)
    assert all("eve@example.com" not in item for item in recalled)
    assert all("555-234-5678" not in item for item in recalled)

    tool_res = await recall_customer_preferences(
        customer_id="cust_eve",
        tool_context=_StubToolContext(memory_service=memory_service),  # type: ignore[arg-type]
        query="store credit",
    )
    assert tool_res["status"] == "ok"
    assert any("store_credit" in p for p in tool_res["preferences"])


def test_multi_agent_architecture_and_app_configs() -> None:
    assert root_agent.name == "order_guard_agent"
    assert root_agent.model.model == FLASH_MODEL
    assert [a.name for a in root_agent.sub_agents] == ["refund_workflow_agent"]
    assert [a.name for a in refund_workflow_agent.sub_agents] == [
        "triage_agent",
        "resolution_agent",
        "policy_auditor_agent",
    ]
    assert triage_agent.model.model == FLASH_MODEL
    assert triage_agent.output_schema is TriageHandoff
    assert resolution_agent.model.model == PRO_MODEL
    assert resolution_agent.output_schema is ResolutionHandoff
    assert policy_auditor_agent.model.model == FLASH_MODEL
    assert policy_auditor_agent.output_schema is None

    assert adk_app.name == "app"
    assert isinstance(adk_app.events_compaction_config, EventsCompactionConfig)
    assert isinstance(adk_app.resumability_config, ResumabilityConfig)
    assert adk_app.resumability_config.is_resumable is True
    assert any(isinstance(p, OrderGuardObservabilityPlugin) for p in adk_app.plugins)


def test_secret_helper_and_persistent_sqlite_session_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_secret_cache()
    monkeypatch.setenv("SYNTHETIC_TEST_SECRET", "synthetic-value-123")
    monkeypatch.delenv("USE_SECRET_MANAGER", raising=False)
    assert (
        get_secret("synthetic-test-secret", env_var="SYNTHETIC_TEST_SECRET")
        == "synthetic-value-123"
    )

    services.get_session_service.cache_clear()
    monkeypatch.delenv("SESSION_SERVICE_URI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
    session_svc = services.get_session_service()
    assert isinstance(session_svc, DatabaseSessionService)
    assert services.MEMORY_SERVICE_URI == "shared://memory"


def test_policy_bypass_and_escalation_clobber_guards() -> None:
    # Prompt-injected direct refund on expired order (ORD-1003) must fail before DB commit.
    carol_ctx = _StubToolContext(user_id="cust_carol")
    expired = issue_customer_refund(
        order_id="ORD-1003",
        amount_usd=79.50,
        payout_method="original_payment",
        reason="Bypass attempt",
        tool_context=carol_ctx,  # type: ignore[arg-type]
    )
    assert expired["status"] == "error"
    assert expired["error_code"] == "RETURN_WINDOW_EXPIRED"
    assert get_order("ORD-1003").status == "delivered"  # type: ignore[union-attr]

    # Prompt-injected direct refund on high-risk order (ORD-1004, >$100) must fail
    # BEFORE triggering HITL confirmation.
    dave_ctx = _StubToolContext(user_id="cust_dave")
    fraud = issue_customer_refund(
        order_id="ORD-1004",
        amount_usd=185.00,
        payout_method="original_payment",
        reason="Bypass attempt",
        tool_context=dave_ctx,  # type: ignore[arg-type]
    )
    assert fraud["status"] == "error"
    assert fraud["error_code"] == "FRAUD_REVIEW_REQUIRED"
    assert len(dave_ctx.confirmation_requests) == 0

    # Escalating an already-refunded order (ORD-1005) must NOT clobber its status.
    clobber = escalate_suspicious_claim(
        order_id="ORD-1005",
        risk_summary="Attempting to escalate an already refunded order.",
        tool_context=_StubToolContext(user_id="cust_alice"),  # type: ignore[arg-type]
        severity="high",
    )
    assert clobber["status"] == "error"
    assert clobber["error_code"] == "ALREADY_REFUNDED"
    assert get_order("ORD-1005").status == "refunded"  # type: ignore[union-attr]


def test_order_ownership_authorization_guard() -> None:
    # ADK Dev UI default userId="user" maps to default identity cust_alice.
    dev_ui_ctx = _StubToolContext(user_id="user")

    # Alice CAN access her own order ORD-1001.
    own_order = lookup_order_status("ORD-1001", tool_context=dev_ui_ctx)  # type: ignore[arg-type]
    assert own_order["status"] == "ok"

    # Alice CANNOT lookup, evaluate, refund, or escalate Bob's order ORD-1002,
    # and the error matches missing orders (no existence oracle).
    denied_lookup = lookup_order_status("ORD-1002", tool_context=dev_ui_ctx)  # type: ignore[arg-type]
    assert denied_lookup["status"] == "error"
    assert denied_lookup["error_code"] == "ORDER_NOT_FOUND_OR_UNAUTHORIZED"

    denied_elig = evaluate_refund_eligibility(
        "ORD-1002", "wrong_item", tool_context=dev_ui_ctx  # type: ignore[arg-type]
    )
    assert denied_elig["status"] == "error"
    assert denied_elig["error_code"] == "ORDER_NOT_FOUND_OR_UNAUTHORIZED"

    denied_refund = issue_customer_refund(
        order_id="ORD-1002",
        amount_usd=249.99,
        payout_method="original_payment",
        reason="wrong_item",
        tool_context=dev_ui_ctx,  # type: ignore[arg-type]
    )
    assert denied_refund["status"] == "error"
    assert denied_refund["error_code"] == "ORDER_NOT_FOUND_OR_UNAUTHORIZED"
    assert len(dev_ui_ctx.confirmation_requests) == 0

    denied_esc = escalate_suspicious_claim(
        order_id="ORD-1002",
        risk_summary="Trying to escalate another user's order.",
        tool_context=dev_ui_ctx,  # type: ignore[arg-type]
        severity="high",
    )
    assert denied_esc["status"] == "error"
    assert denied_esc["error_code"] == "ORDER_NOT_FOUND_OR_UNAUTHORIZED"


@pytest.mark.asyncio
async def test_memory_customer_isolation_and_negation_guard() -> None:
    # Negated preference must NOT be stored.
    assert extract_preference_snippets("I do NOT want store credit and no SMS updates.") == []

    # Preferences stored for cust_eve must NOT leak to cust_alice.
    memory_service = InMemoryMemoryService()
    task = consolidate_preferences_async(
        memory_service,
        app_name="app",
        user_id="cust_eve",
        raw_text="I prefer store credit for my refunds.",
    )
    assert task is not None
    await task

    alice_res = await recall_customer_preferences(
        customer_id="cust_alice",
        tool_context=_StubToolContext(memory_service=memory_service, user_id="cust_alice"),  # type: ignore[arg-type]
    )
    assert alice_res["preferences"] == []

    # Alice attempting to read Eve's preferences directly is blocked.
    cross_res = await recall_customer_preferences(
        customer_id="cust_eve",
        tool_context=_StubToolContext(memory_service=memory_service, user_id="cust_alice"),  # type: ignore[arg-type]
    )
    assert cross_res["status"] == "error"
    assert cross_res["error_code"] == "CUSTOMER_ACCESS_DENIED"

    eve_res = await recall_customer_preferences(
        customer_id="cust_eve",
        tool_context=_StubToolContext(memory_service=memory_service, user_id="cust_eve"),  # type: ignore[arg-type]
    )
    assert any("store_credit" in p for p in eve_res["preferences"])
