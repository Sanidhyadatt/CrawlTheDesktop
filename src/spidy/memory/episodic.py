"""Tier 2: Local SQLite Episodic Memory (%APPDATA%\\Spidy\\spidy_memory.db)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EpisodicMemory:
    """Local SQLite store for conversation episodes and explicit remembered facts."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_utterance TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    response TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def log_episode(
        self,
        *,
        session_id: str,
        user_utterance: str,
        intent: str,
        entities: dict[str, Any] | None = None,
        response: str,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodes (timestamp, session_id, user_utterance, intent, entities_json, response)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    session_id,
                    user_utterance,
                    intent,
                    json.dumps(entities or {}),
                    response,
                ),
            )
            return int(cur.lastrowid or 0)

    def upsert_memory(
        self, key: str, content: str, *, metadata: dict[str, Any] | None = None
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, content, metadata_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (key, content, json.dumps(metadata or {}), ts),
            )

    def delete_memory(self, key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (key,))
            return cur.rowcount > 0

    def list_recent_episodes(
        self, *, session_id: str | None = None, limit: int = 10
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if session_id is not None:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "session_id": row["session_id"],
                "user_utterance": row["user_utterance"],
                "intent": row["intent"],
                "entities": json.loads(row["entities_json"]),
                "response": row["response"],
                "tier": "episodic",
            }
            for row in rows
        ]

    def search_keywords(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """SQLite keyword fallback search across stored facts and past episodes."""
        stop_words = {"the", "and", "for", "that", "this", "with", "you", "are", "what", "how"}
        tokens = [
            tok.strip(".,!?;:\"'").lower()
            for tok in query.split()
            if len(tok.strip(".,!?;:\"'")) >= 3
        ]
        keywords = [t for t in tokens if t not in stop_words] or tokens

        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            # 1. Explicit remembered facts/preferences first
            mem_rows = conn.execute(
                "SELECT key, content, metadata_json, updated_at FROM memories ORDER BY updated_at DESC"
            ).fetchall()
            scored_mems: list[tuple[int, sqlite3.Row]] = []
            for row in mem_rows:
                text_lower = str(row["content"]).lower()
                hits = sum(1 for kw in keywords if kw in text_lower)
                # Always include explicit preferences with a base score of 1 if no keywords matched
                score = hits * 3 + (1 if not keywords else 0)
                if score > 0:
                    scored_mems.append((score, row))
            scored_mems.sort(key=lambda item: item[0], reverse=True)

            for score, row in scored_mems[:limit]:
                results.append(
                    {
                        "key": row["key"],
                        "content": row["content"],
                        "metadata": json.loads(row["metadata_json"]),
                        "timestamp": row["updated_at"],
                        "score": float(score),
                        "tier": "episodic_fallback",
                    }
                )

            if len(results) < limit and keywords:
                remaining = limit - len(results)
                ep_rows = conn.execute(
                    "SELECT id, timestamp, user_utterance, intent, response FROM episodes ORDER BY id DESC LIMIT 100"
                ).fetchall()
                for row in ep_rows:
                    combined = f"{row['user_utterance']} {row['response']}".lower()
                    hits = sum(1 for kw in keywords if kw in combined)
                    if hits > 0:
                        results.append(
                            {
                                "key": f"episode:{row['id']}",
                                "content": f"User said: {row['user_utterance']} (Reply: {row['response']})",
                                "metadata": {"intent": row["intent"]},
                                "timestamp": row["timestamp"],
                                "score": float(hits),
                                "tier": "episodic",
                            }
                        )
                        remaining -= 1
                        if remaining <= 0:
                            break

        return results[:limit]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM episodes")
            conn.execute("DELETE FROM memories")
