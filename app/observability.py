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

"""Structured JSON logging, PII redaction, OpenTelemetry tracing, and ADK plugin.

Covers:
- Structured JSON logging (zero bare `print`s)
- PII scrubbing before logging or memory writes (Luhn-checked cards, emails,
  phones, SSNs + optional Cloud DLP hook)
- Intent vs. outcome logging (`before_tool_callback` / `after_tool_callback` + latency)
- Distributed tracing via OpenTelemetry (`opentelemetry.trace` spanning full tool calls)
- Policy guardrails (`on_tool_error_callback` + `after_model_callback` PII hygiene)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Span

from app.schemas import ToolError

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string satisfies the Luhn checksum (PAN validation)."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if _passes_luhn(digits):
        return "[REDACTED_CARD]"
    return match.group(0)


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON payloads for Cloud Logging / stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


DEFAULT_CUSTOMER_ID = "cust_alice"


def normalize_customer_id(raw_user_id: str | None) -> str:
    """Resolve a session user_id to a canonical synthetic customer ID.

    Explicit synthetic IDs (`cust_*`) are preserved; generic IDs (such as ADK
    Dev UI's default `"user"`) map to `ORDER_GUARD_DEFAULT_CUSTOMER_ID` (`cust_alice`).
    """
    if raw_user_id:
        cleaned = str(raw_user_id).strip()
        if cleaned.startswith("cust_"):
            return cleaned
    return os.environ.get("ORDER_GUARD_DEFAULT_CUSTOMER_ID", DEFAULT_CUSTOMER_ID)


def get_logger(name: str = "order_guard") -> logging.Logger:
    """Return a logger configured with structured JSON output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(os.environ.get("ORDER_GUARD_LOG_LEVEL", "INFO").upper())
    return logger


logger = get_logger("order_guard")
tracer = trace.get_tracer("order_guard.observability")


def _redact_with_cloud_dlp(text: str) -> str | None:
    """Optional Google Cloud DLP de-identification hook when enabled in GCP."""
    if os.environ.get("ENABLE_CLOUD_DLP", "").lower() not in {"1", "true", "yes"}:
        return None
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project_id or project_id == "your-gcp-project-id":
        return None
    try:
        from google.cloud import dlp_v2

        dlp = dlp_v2.DlpServiceClient()
        parent = f"projects/{project_id}"
        inspect_config = {
            "info_types": [
                {"name": "EMAIL_ADDRESS"},
                {"name": "PHONE_NUMBER"},
                {"name": "CREDIT_CARD_NUMBER"},
                {"name": "US_SOCIAL_SECURITY_NUMBER"},
            ]
        }
        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {"primitive_transformation": {"replace_with_info_type_config": {}}}
                ]
            }
        }
        response = dlp.deidentify_content(
            request={
                "parent": parent,
                "deidentify_config": deidentify_config,
                "inspect_config": inspect_config,
                "item": {"value": text},
            }
        )
        return response.item.value
    except Exception as exc:
        logger.warning(
            "Cloud DLP redaction unavailable (%s); falling back to local regex.",
            type(exc).__name__,
        )
        return None


def redact_pii(text: str) -> str:
    """Scrub emails, phone numbers, Luhn-valid credit cards, and SSNs from text."""
    if not text:
        return text
    dlp_result = _redact_with_cloud_dlp(text)
    cleaned = dlp_result if dlp_result is not None else text
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_SSN]", cleaned)
    cleaned = _CARD_RE.sub(_redact_card_match, cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def redact_payload(value: Any) -> Any:
    """Recursively redact PII across dicts, lists, and strings."""
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {k: redact_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_payload(item) for item in value)
    return value


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Emit a structured, PII-redacted JSON log event."""
    safe_fields = redact_payload({"event": event, **fields})
    logger.log(level, event, extra={"structured_fields": safe_fields})


class OrderGuardObservabilityPlugin(BasePlugin):
    """ADK plugin providing intent-vs-outcome logging, OTel spans, and guardrails."""

    def __init__(self, name: str = "order_guard_observability") -> None:
        super().__init__(name=name)
        self._tool_start_times: dict[str, float] = {}
        self._tool_spans: dict[str, Span] = {}

    def _call_key(self, tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None)
        if call_id:
            return str(call_id)
        invocation_id = getattr(tool_context, "invocation_id", "local")
        return f"{invocation_id}:{tool.name}"

    def _close_span(
        self,
        key: str,
        *,
        status: str,
        latency_ms: float,
    ) -> None:
        span = self._tool_spans.pop(key, None)
        if span is not None:
            span.set_attribute("order_guard.tool.status", status)
            span.set_attribute("order_guard.tool.latency_ms", latency_ms)
            span.end()

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Log intended tool call, start OTel span, and enforce pre-call guardrails."""
        key = self._call_key(tool, tool_context)
        safe_args = redact_payload(tool_args)

        log_event(
            "tool_intent",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            tool_name=tool.name,
            intended_args=safe_args,
        )

        # Deterministic policy guardrail: block negative or zero refund attempts immediately.
        if tool.name == "issue_customer_refund":
            raw_amount = tool_args.get("amount_usd")
            if isinstance(raw_amount, (int, float)) and raw_amount <= 0:
                return ToolError(
                    error_code="POLICY_GUARDRAIL_INVALID_AMOUNT",
                    message="Refund amount must be greater than $0.00.",
                    recovery_hint=(
                        "Verify the order total via lookup_order_status and pass a "
                        "positive amount_usd not exceeding the order total."
                    ),
                ).model_dump()

        self._tool_start_times[key] = time.perf_counter()
        span = tracer.start_span(f"order_guard.tool.{tool.name}")
        span.set_attribute("order_guard.tool.name", tool.name)
        span.set_attribute("order_guard.tool.args", json.dumps(safe_args, default=str))
        self._tool_spans[key] = span
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """End OTel span and log actual tool outcome + measured latency."""
        key = self._call_key(tool, tool_context)
        started = self._tool_start_times.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0
        safe_result = redact_payload(result)
        outcome_status = (
            safe_result.get("status", "unknown")
            if isinstance(safe_result, dict)
            else "unknown"
        )

        self._close_span(key, status=str(outcome_status), latency_ms=latency_ms)

        log_event(
            "tool_outcome",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            tool_name=tool.name,
            outcome_status=outcome_status,
            latency_ms=latency_ms,
            outcome_summary=safe_result,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Close active span and convert unexpected tool exceptions into ToolError."""
        key = self._call_key(tool, tool_context)
        started = self._tool_start_times.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2) if started else 0.0
        self._close_span(key, status="exception", latency_ms=latency_ms)

        log_event(
            "tool_exception",
            level=logging.ERROR,
            tool_name=tool.name,
            error_type=type(error).__name__,
            error_message=redact_pii(str(error)),
        )
        return ToolError(
            error_code="TOOL_EXECUTION_ERROR",
            message=f"Tool '{tool.name}' could not complete the request.",
            recovery_hint=(
                "Check the input arguments against the tool schema, retry with valid "
                "values, or explain the issue clearly to the customer."
            ),
        ).model_dump()

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Guardrail: scrub any accidental raw PII from model responses."""
        if not llm_response.content or not llm_response.content.parts:
            return None

        redacted_any = False
        new_parts: list[types.Part] = []
        for part in llm_response.content.parts:
            if part.text:
                cleaned = redact_pii(part.text)
                if cleaned != part.text:
                    redacted_any = True
                    new_parts.append(types.Part.from_text(text=cleaned))
                    continue
            new_parts.append(part)

        if redacted_any:
            log_event(
                "policy_guardrail_pii_scrub",
                level=logging.WARNING,
                agent_name=callback_context.agent_name,
            )
            cloned = llm_response.model_copy(deep=True)
            if cloned.content is not None:
                cloned.content.parts = new_parts
            return cloned
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Trigger off-hot-path preference consolidation scoped by customer_id."""
        if agent.name not in {"order_guard_agent", "triage_agent"}:
            return None

        from app.memory import consolidate_preferences_async

        invocation_id = getattr(callback_context, "invocation_id", None)
        state = getattr(callback_context, "state", None)
        if invocation_id and state is not None:
            if state.get("_last_memory_invocation_id") == invocation_id:
                return None

        user_content = getattr(callback_context, "user_content", None)
        raw_text = ""
        if user_content and getattr(user_content, "parts", None):
            raw_text = " ".join(
                p.text for p in user_content.parts if getattr(p, "text", None)
            )
        if not raw_text:
            return None

        invocation_ctx = getattr(callback_context, "_invocation_context", None)
        memory_service = getattr(invocation_ctx, "memory_service", None)
        session = getattr(invocation_ctx, "session", None)
        if memory_service and session:
            # Resolve using the same canonical customer identity helper as tools.py
            # so Dev UI's default userId="user" maps consistently to cust_alice.
            target_user_id = normalize_customer_id(
                (state.get("active_customer_id") if state is not None else None)
                or session.user_id
            )
            task = consolidate_preferences_async(
                memory_service,
                app_name=session.app_name,
                user_id=target_user_id,
                raw_text=raw_text,
            )
            if task is not None and invocation_id and state is not None:
                state["_last_memory_invocation_id"] = invocation_id
        return None
