"""
Feedback storage using SQLite.

Schema:
  feedback(id, question, answer, rating, comment, created_at)
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/feedback.db")


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                question    TEXT    NOT NULL,
                answer      TEXT    NOT NULL,
                rating      TEXT    NOT NULL CHECK(rating IN ('positive','negative')),
                comment     TEXT,
                created_at  TEXT    NOT NULL
            )
        """)


def insert_feedback(question: str, answer: str, rating: str, comment: str | None) -> int:
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO feedback (question, answer, rating, comment, created_at) VALUES (?,?,?,?,?)",
            (question, answer, rating, comment, datetime.now(timezone.utc).isoformat()),
        )
        return cur.lastrowid


def get_stats() -> dict:
    with _conn() as con:
        total = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        positive = con.execute("SELECT COUNT(*) FROM feedback WHERE rating='positive'").fetchone()[0]
        negative = con.execute("SELECT COUNT(*) FROM feedback WHERE rating='negative'").fetchone()[0]
        recent = con.execute(
            "SELECT question, answer, rating, comment, created_at FROM feedback ORDER BY id DESC LIMIT 10"
        ).fetchall()
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_rate": round(positive / total, 3) if total else 0.0,
        "recent": [dict(r) for r in recent],
    }
