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

"""Automated golden-dataset evaluation suite for OrderGuard.

Validates trajectory conformance, Pydantic output schemas, HITL pause/resume
enforcement, and async semantic memory preference overrides across every case
in `tests/eval/datasets/golden_dataset.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from google.adk.memory import InMemoryMemoryService
from google.adk.tools.tool_confirmation import ToolConfirmation

from app.database import init_db
from app.memory import consolidate_preferences_async
from app.schemas import (
    EscalateClaimOutput,
    EvaluateEligibilityOutput,
    IssueRefundOutput,
    LookupOrderOutput,
    ToolError,
)
from app.tools import (
    escalate_suspicious_claim,
    evaluate_refund_eligibility,
    issue_customer_refund,
    lookup_order_status,
    recall_customer_preferences,
)

GOLDEN_PATH = Path(__file__).parent / "datasets" / "golden_dataset.json"
GOLDEN_CASES = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


class _EvalToolContext:
    def __init__(
        self,
        *,
        memory_service: InMemoryMemoryService,
        user_id: str,
        tool_confirmation: ToolConfirmation | None = None,
    ) -> None:
        self._memory_service = memory_service
        self._user_id = user_id
        self.tool_confirmation = tool_confirmation
        self.confirmations: list[dict[str, Any]] = []

    def request_confirmation(
        self, *, hint: str | None = None, payload: Any | None = None
    ) -> None:
        self.confirmations.append({"hint": hint, "payload": payload})

    async def search_memory(self, query: str):
        return await self._memory_service.search_memory(
            app_name="app",
            user_id=self._user_id,
            query=query,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c["case_id"] for c in GOLDEN_CASES])
async def test_golden_dataset_trajectory_schema_and_memory(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / f"{case['case_id']}.db"
    monkeypatch.setenv("ORDER_GUARD_DB_PATH", str(db_file))
    init_db(db_file, reset=True)

    memory_service = InMemoryMemoryService()
    if case["seeded_memory_text"]:
        task = consolidate_preferences_async(
            memory_service,
            app_name="app",
            user_id=case["customer_id"],
            raw_text=case["seeded_memory_text"],
        )
        assert task is not None
        await task

    eval_ctx = _EvalToolContext(
        memory_service=memory_service,
        user_id=case["customer_id"],
    )

    trajectory: list[str] = []

    # 1. Lookup order
    trajectory.append("lookup_order_status")
    order_res = lookup_order_status(case["order_id"], tool_context=eval_ctx)  # type: ignore[arg-type]
    if case["expected_final_status"] == "error":
        parsed_err = ToolError(**order_res)
        assert parsed_err.error_code == case["expected_eligibility_action"]
        assert parsed_err.recovery_hint
        assert trajectory == case["expected_trajectory"]
        return

    parsed_order = LookupOrderOutput(**order_res)

    # 2. Deterministic eligibility check
    trajectory.append("evaluate_refund_eligibility")
    elig_res = evaluate_refund_eligibility(
        case["order_id"], case["reason"], tool_context=eval_ctx  # type: ignore[arg-type]
    )
    parsed_elig = EvaluateEligibilityOutput(**elig_res)
    assert parsed_elig.recommended_action == case["expected_eligibility_action"]
    assert parsed_elig.requires_human_approval is case["expected_requires_hitl"]

    if parsed_elig.recommended_action == "deny_policy_window":
        assert trajectory == case["expected_trajectory"]
        return

    if parsed_elig.recommended_action == "escalate_fraud_review":
        trajectory.append("escalate_suspicious_claim")
        esc_res = escalate_suspicious_claim(
            order_id=case["order_id"],
            risk_summary="High risk score and multiple prior chargebacks flagged by triage.",
            tool_context=eval_ctx,  # type: ignore[arg-type]
            severity="high",
        )
        parsed_esc = EscalateClaimOutput(**esc_res)
        assert parsed_esc.status == "escalated"
        assert trajectory == case["expected_trajectory"]
        return

    # 3. Semantic memory recall for preference override
    trajectory.append("recall_customer_preferences")
    pref_res = await recall_customer_preferences(
        customer_id=case["customer_id"],
        tool_context=eval_ctx,  # type: ignore[arg-type]
    )
    payout_method = (
        "store_credit"
        if any("store_credit" in p for p in pref_res["preferences"])
        else "original_payment"
    )
    assert payout_method == case["expected_payout_method"]

    # 4. Issue refund (verifying HITL pause + confirmed resume when > $100)
    trajectory.append("issue_customer_refund")
    first_res = issue_customer_refund(
        order_id=case["order_id"],
        amount_usd=parsed_order.order.amount_usd,
        payout_method=payout_method,
        reason=case["reason"],
        tool_context=eval_ctx,  # type: ignore[arg-type]
    )
    parsed_first = IssueRefundOutput(**first_res)

    if case["expected_requires_hitl"]:
        assert parsed_first.status == "pending_human_approval"
        assert len(eval_ctx.confirmations) == 1
        approved_ctx = _EvalToolContext(
            memory_service=memory_service,
            user_id=case["customer_id"],
            tool_confirmation=ToolConfirmation(confirmed=True),
        )
        resumed = issue_customer_refund(
            order_id=case["order_id"],
            amount_usd=parsed_order.order.amount_usd,
            payout_method=payout_method,
            reason=case["reason"],
            tool_context=approved_ctx,  # type: ignore[arg-type]
        )
        parsed_final = IssueRefundOutput(**resumed)
    else:
        parsed_final = parsed_first

    assert parsed_final.status == case["expected_final_status"]
    assert parsed_final.payout_method == case["expected_payout_method"]
    assert trajectory == case["expected_trajectory"]


@pytest.mark.asyncio
async def test_runner_in_process_with_database_session_and_plugin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real ADK Runner + App + DatabaseSessionService + ObservabilityPlugin.

    Uses a deterministic scripted `BaseLlm` so CI/CD verifies actual ADK runtime
    wiring (agent execution, tool invocation, plugin callbacks, PII scrubbing,
    and SQLite session persistence) without requiring live API quota.
    """
    from collections.abc import AsyncGenerator

    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import DatabaseSessionService
    from google.genai import types

    from app.database import get_order
    from app.observability import OrderGuardObservabilityPlugin

    db_file = tmp_path / "runner_ledger.db"
    monkeypatch.setenv("ORDER_GUARD_DB_PATH", str(db_file))
    init_db(db_file, reset=True)

    class _ScriptedLlm(BaseLlm):
        model: str = "scripted-eval-llm"
        turn: int = 0

        async def generate_content_async(
            self, llm_request: LlmRequest, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            self.turn += 1
            if self.turn == 1:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="issue_customer_refund",
                                args={
                                    "order_id": "ORD-1002",
                                    "amount_usd": 249.99,
                                    "payout_method": "original_payment",
                                    "reason": "wrong_item",
                                },
                            )
                        ],
                    )
                )
            else:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text="Paused for supervisor approval; contact bob@example.com."
                            )
                        ],
                    )
                )

    test_agent = LlmAgent(
        name="triage_agent",
        model=_ScriptedLlm(),
        tools=[issue_customer_refund],
    )
    test_app = App(
        name="app",
        root_agent=test_agent,
        plugins=[OrderGuardObservabilityPlugin()],
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=4,
            overlap_size=1,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    session_svc = DatabaseSessionService(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    )
    memory_svc = InMemoryMemoryService()
    runner = Runner(
        app=test_app,
        session_service=session_svc,
        memory_service=memory_svc,
        auto_create_session=True,
    )

    msg = types.Content(
        role="user",
        parts=[types.Part.from_text(text="Please refund ORD-1002 ($249.99).")],
    )
    saw_hitl_request = False
    final_texts: list[str] = []
    async for event in runner.run_async(
        user_id="cust_bob",
        session_id="eval_sess_1",
        new_message=msg,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if (
                    getattr(part, "function_call", None)
                    and part.function_call.name == "adk_request_confirmation"
                ):
                    saw_hitl_request = True
                if part.text:
                    final_texts.append(part.text)

    # HITL gate fired through real ADK Runner and left ORD-1002 un-refunded in SQLite.
    assert saw_hitl_request is True
    assert get_order("ORD-1002").status == "delivered"  # type: ignore[union-attr]
    # after_model_callback scrubbed raw PII if any model text was emitted.
    assert all("bob@example.com" not in t for t in final_texts)
