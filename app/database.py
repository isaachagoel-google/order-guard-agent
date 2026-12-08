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

"""Deterministic synchronous ACID SQLite ledger for OrderGuard.

Strictly separated from async semantic user memory (`app/memory.py`):
- This module is the local-dev/demo source of truth for orders, refunds, and escalations.
- All financial state transitions run inside `BEGIN IMMEDIATE` SQLite transactions
  with WAL mode, busy_timeout, and full deterministic policy invariant checks.
- Data is 100% synthetic toy e-commerce data for local dev and automated evals.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import OrderRecord

DEFAULT_DB_PATH = Path(".adk") / "order_guard_ledger.db"

RETURN_WINDOW_DAYS = 30
FRAUD_RISK_THRESHOLD = 0.75
CHARGEBACK_ESCALATION_THRESHOLD = 3

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[Path] = set()

SYNTHETIC_ORDERS: tuple[OrderRecord, ...] = (
    OrderRecord(
        order_id="ORD-1001",
        customer_id="cust_alice",
        item_name="Wireless Mechanical Keyboard",
        amount_usd=45.00,
        status="delivered",
        days_since_delivery=5,
        customer_risk_score=0.05,
        prior_chargebacks=0,
    ),
    OrderRecord(
        order_id="ORD-1002",
        customer_id="cust_bob",
        item_name="Noise-Cancelling Studio Headphones",
        amount_usd=249.99,
        status="delivered",
        days_since_delivery=3,
        customer_risk_score=0.10,
        prior_chargebacks=0,
    ),
    OrderRecord(
        order_id="ORD-1003",
        customer_id="cust_carol",
        item_name="Ergonomic Laptop Stand",
        amount_usd=79.50,
        status="delivered",
        days_since_delivery=45,
        customer_risk_score=0.08,
        prior_chargebacks=0,
    ),
    OrderRecord(
        order_id="ORD-1004",
        customer_id="cust_dave",
        item_name="4K Portable Monitor",
        amount_usd=185.00,
        status="delivered",
        days_since_delivery=2,
        customer_risk_score=0.92,
        prior_chargebacks=4,
    ),
    OrderRecord(
        order_id="ORD-1005",
        customer_id="cust_alice",
        item_name="USB-C Braided Cable Pack",
        amount_usd=32.00,
        status="refunded",
        days_since_delivery=10,
        customer_risk_score=0.05,
        prior_chargebacks=0,
    ),
    OrderRecord(
        order_id="ORD-1006",
        customer_id="cust_eve",
        item_name="Smart Desk Lamp",
        amount_usd=68.00,
        status="delivered",
        days_since_delivery=4,
        customer_risk_score=0.04,
        prior_chargebacks=0,
    ),
)


def get_db_path() -> Path:
    """Resolve the SQLite ledger file path from env or default under `.adk/`."""
    raw = os.environ.get("ORDER_GUARD_DB_PATH")
    path = Path(raw) if raw else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = (db_path or get_db_path()).resolve()
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(db_path: Path | None = None, *, reset: bool = False) -> Path:
    """Create tables and idempotently seed synthetic orders once per DB path."""
    path = (db_path or get_db_path()).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    with _INIT_LOCK:
        if not reset and path in _INITIALIZED_PATHS and path.exists():
            return path

        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            if reset:
                conn.execute("DROP TABLE IF EXISTS refunds;")
                conn.execute("DROP TABLE IF EXISTS escalations;")
                conn.execute("DROP TABLE IF EXISTS orders;")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    status TEXT NOT NULL,
                    days_since_delivery INTEGER NOT NULL,
                    customer_risk_score REAL NOT NULL,
                    prior_chargebacks INTEGER NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
                    amount_usd REAL NOT NULL,
                    payout_method TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    ticket_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
                    severity TEXT NOT NULL,
                    risk_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

            for order in SYNTHETIC_ORDERS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO orders (
                        order_id, customer_id, item_name, amount_usd, currency,
                        status, days_since_delivery, customer_risk_score, prior_chargebacks
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        order.order_id,
                        order.customer_id,
                        order.item_name,
                        order.amount_usd,
                        order.currency,
                        order.status,
                        order.days_since_delivery,
                        order.customer_risk_score,
                        order.prior_chargebacks,
                    ),
                )
            conn.execute("COMMIT;")
            _INITIALIZED_PATHS.add(path)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()
    return path


def get_order(order_id: str, db_path: Path | None = None) -> OrderRecord | None:
    """Fetch a single order from the ACID ledger, initializing once if needed."""
    path = init_db(db_path)
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?;", (order_id,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return OrderRecord(**dict(row))


def record_refund(
    *,
    order_id: str,
    amount_usd: float,
    payout_method: str,
    reason: str,
    db_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Atomically verify policy invariants, record a refund, and mark order refunded.

    Returns:
        `(refund_id, None)` on success, or `(None, error_code)` if any ACID or
        deterministic policy invariant prevents the refund.
    """
    path = init_db(db_path)
    refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(UTC).isoformat()

    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        row = conn.execute(
            """
            SELECT amount_usd, status, days_since_delivery,
                   customer_risk_score, prior_chargebacks
            FROM orders WHERE order_id = ?;
            """,
            (order_id,),
        ).fetchone()
        if row is None:
            conn.execute("ROLLBACK;")
            return None, "ORDER_NOT_FOUND"
        if row["status"] == "refunded":
            conn.execute("ROLLBACK;")
            return None, "ALREADY_REFUNDED"
        if row["status"] == "escalated":
            conn.execute("ROLLBACK;")
            return None, "ORDER_ESCALATED"
        if row["status"] != "delivered":
            conn.execute("ROLLBACK;")
            return None, "ORDER_NOT_DELIVERED"
        if (
            float(row["customer_risk_score"]) >= FRAUD_RISK_THRESHOLD
            or int(row["prior_chargebacks"]) >= CHARGEBACK_ESCALATION_THRESHOLD
        ):
            conn.execute("ROLLBACK;")
            return None, "FRAUD_REVIEW_REQUIRED"
        if int(row["days_since_delivery"]) > RETURN_WINDOW_DAYS:
            conn.execute("ROLLBACK;")
            return None, "RETURN_WINDOW_EXPIRED"
        if amount_usd > float(row["amount_usd"]) + 1e-6:
            conn.execute("ROLLBACK;")
            return None, "AMOUNT_EXCEEDS_ORDER_TOTAL"

        conn.execute(
            """
            INSERT INTO refunds (
                refund_id, order_id, amount_usd, payout_method, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            (refund_id, order_id, amount_usd, payout_method, reason, now),
        )
        conn.execute(
            "UPDATE orders SET status = 'refunded' WHERE order_id = ?;",
            (order_id,),
        )
        conn.execute("COMMIT;")
        return refund_id, None
    except sqlite3.IntegrityError:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        return None, "ALREADY_REFUNDED"
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def record_escalation(
    *,
    order_id: str,
    severity: str,
    risk_summary: str,
    db_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Atomically create a Trust & Safety escalation ticket for an order."""
    path = init_db(db_path)
    ticket_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now(UTC).isoformat()

    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        row = conn.execute(
            "SELECT status FROM orders WHERE order_id = ?;", (order_id,)
        ).fetchone()
        if row is None:
            conn.execute("ROLLBACK;")
            return None, "ORDER_NOT_FOUND"
        if row["status"] == "refunded":
            conn.execute("ROLLBACK;")
            return None, "ALREADY_REFUNDED"
        if row["status"] == "escalated":
            conn.execute("ROLLBACK;")
            return None, "ALREADY_ESCALATED"

        conn.execute(
            """
            INSERT INTO escalations (
                ticket_id, order_id, severity, risk_summary, created_at
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (ticket_id, order_id, severity, risk_summary, now),
        )
        conn.execute(
            "UPDATE orders SET status = 'escalated' WHERE order_id = ?;",
            (order_id,),
        )
        conn.execute("COMMIT;")
        return ticket_id, None
    except sqlite3.IntegrityError:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        return None, "ALREADY_ESCALATED"
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()
