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

"""Async background semantic memory for customer preferences.

Cleanly separated from the synchronous ACID SQLite ledger (`app/database.py`):
- Never stores financial ledger state, order totals, or raw PII.
- Extracts fuzzy customer preferences (e.g. "prefers store credit + SMS updates"),
  scrubs PII via `redact_pii`, and consolidates into ADK `MemoryService` off the
  hot path via `asyncio.create_task`.
"""

from __future__ import annotations

import asyncio
import logging
import re

from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.genai import types

from app.observability import log_event, redact_pii

_PREFERENCE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(store credit|gift card|credit instead)\b", re.IGNORECASE),
        "Customer prefers refund payout as store credit (store_credit).",
    ),
    (
        re.compile(r"\b(original payment|back to my card|original card)\b", re.IGNORECASE),
        "Customer prefers refund payout to original payment (original_payment).",
    ),
    (
        re.compile(r"\b(sms|text message|text updates)\b", re.IGNORECASE),
        "Customer prefers SMS notification updates.",
    ),
    (
        re.compile(r"\b(email updates|notify me by email|via email)\b", re.IGNORECASE),
        "Customer prefers email notification updates.",
    ),
)

# Track active background tasks so they are not garbage-collected mid-flight.
_BACKGROUND_TASKS: set[asyncio.Task[None]] = set()


_NEGATION_RE = re.compile(
    r"\b(?:no|not|don't|do not|never|avoid|without|hate|dislike)\b(?:\s+\w+){0,3}\s*$",
    re.IGNORECASE,
)


def extract_preference_snippets(raw_text: str) -> list[str]:
    """Extract normalized, PII-redacted preference statements from user text.

    Skips negated mentions such as "I do NOT want store credit" or "no SMS".
    """
    sanitized = redact_pii(raw_text)
    snippets: list[str] = []
    for pattern, canonical in _PREFERENCE_PATTERNS:
        match = pattern.search(sanitized)
        if not match:
            continue
        prefix = sanitized[max(0, match.start() - 40) : match.start()]
        if _NEGATION_RE.search(prefix):
            continue
        snippets.append(canonical)
    return snippets


async def _persist_preferences(
    memory_service: BaseMemoryService,
    *,
    app_name: str,
    user_id: str,
    snippets: list[str],
) -> None:
    """Background coroutine that writes PII-scrubbed preferences into MemoryService."""
    try:
        events = [
            Event(
                author="preference_consolidator",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=redact_pii(snippet))],
                ),
            )
            for snippet in snippets
        ]
        await memory_service.add_events_to_memory(
            app_name=app_name,
            user_id=user_id,
            events=events,
            custom_metadata={"category": "customer_preference", "pii_scrubbed": True},
        )
        log_event(
            "async_memory_consolidated",
            app_name=app_name,
            user_id=user_id,
            preference_count=len(events),
        )
    except Exception as exc:
        log_event(
            "async_memory_consolidation_failed",
            level=logging.WARNING,
            app_name=app_name,
            user_id=user_id,
            error_type=type(exc).__name__,
        )


def consolidate_preferences_async(
    memory_service: BaseMemoryService,
    *,
    app_name: str,
    user_id: str,
    raw_text: str,
) -> asyncio.Task[None] | None:
    """Schedule background memory consolidation via `asyncio.create_task`.

    Returns the created `asyncio.Task` (useful for awaiting in unit tests), or
    `None` if no preference signals were detected or no event loop is running.
    """
    snippets = extract_preference_snippets(raw_text)
    if not snippets:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(
        _persist_preferences(
            memory_service,
            app_name=app_name,
            user_id=user_id,
            snippets=snippets,
        )
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


async def search_customer_preferences(
    memory_service: BaseMemoryService,
    *,
    app_name: str,
    user_id: str,
    query: str = "refund payout and notification preferences",
) -> list[str]:
    """Query ADK `MemoryService` for a customer's stored preferences."""
    response = await memory_service.search_memory(
        app_name=app_name,
        user_id=user_id,
        query=query,
    )
    results: list[str] = []
    for entry in getattr(response, "memories", []) or []:
        content = getattr(entry, "content", None)
        if not content or not getattr(content, "parts", None):
            continue
        for part in content.parts:
            text = getattr(part, "text", None)
            if text and text not in results:
                results.append(text)
    return results
