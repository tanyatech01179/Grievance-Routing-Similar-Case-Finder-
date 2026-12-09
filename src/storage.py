"""Local SQLite persistence for human reviewer decisions on synthetic cases.

Stores reviewer actions (`accepted`, `changed`, `rejected_uncertain`) locally
using synthetic tracking IDs. Never connects to any external or government system.
"""

from __future__ import annotations

import csv
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional


DEFAULT_DB_PATH = Path("data/review_log.db")


class ReviewStorage:
    """SQLite-backed log of human reviewer triage decisions."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_decisions (
                    review_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    synthetic_input_id TEXT NOT NULL,
                    masked_text TEXT NOT NULL,
                    redaction_summary TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    predicted_queue TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    routing_status TEXT NOT NULL,
                    reviewer_action TEXT NOT NULL,
                    final_category TEXT NOT NULL,
                    final_queue TEXT NOT NULL,
                    reviewer_notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def record_decision(
        self,
        masked_text: str,
        redaction_summary: str,
        predicted_category: str,
        predicted_queue: str,
        confidence: float,
        routing_status: str,
        reviewer_action: str,
        final_category: str,
        final_queue: str,
        reviewer_notes: str = "",
        synthetic_input_id: Optional[str] = None,
    ) -> str:
        if reviewer_action not in {"accepted", "changed", "rejected_uncertain"}:
            raise ValueError(f"Unsupported reviewer_action: {reviewer_action}")

        review_id = f"REV-{uuid.uuid4().hex[:8].upper()}"
        syn_id = synthetic_input_id or f"DEMO-IN-{uuid.uuid4().hex[:6].upper()}"
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_decisions (
                    review_id, created_at, synthetic_input_id, masked_text,
                    redaction_summary, predicted_category, predicted_queue,
                    confidence, routing_status, reviewer_action,
                    final_category, final_queue, reviewer_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    created_at,
                    syn_id,
                    masked_text,
                    redaction_summary,
                    predicted_category,
                    predicted_queue,
                    float(confidence),
                    routing_status,
                    reviewer_action,
                    final_category,
                    final_queue,
                    reviewer_notes.strip(),
                ),
            )
            conn.commit()
        return review_id

    def list_decisions(self, limit: int = 200) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM review_decisions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary_counts(self) -> Dict[str, object]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM review_decisions").fetchone()[0]
            by_action = {
                r["reviewer_action"]: r["cnt"]
                for r in conn.execute(
                    "SELECT reviewer_action, COUNT(*) AS cnt FROM review_decisions GROUP BY reviewer_action"
                ).fetchall()
            }
            by_final_cat = {
                r["final_category"]: r["cnt"]
                for r in conn.execute(
                    "SELECT final_category, COUNT(*) AS cnt FROM review_decisions GROUP BY final_category"
                ).fetchall()
            }
        return {
            "total": int(total),
            "by_action": by_action,
            "by_final_category": by_final_cat,
        }

    def export_csv(self, output_path: str | Path) -> Path:
        rows = self.list_decisions(limit=10000)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "review_id",
            "created_at",
            "synthetic_input_id",
            "masked_text",
            "redaction_summary",
            "predicted_category",
            "predicted_queue",
            "confidence",
            "routing_status",
            "reviewer_action",
            "final_category",
            "final_queue",
            "reviewer_notes",
        ]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return out
