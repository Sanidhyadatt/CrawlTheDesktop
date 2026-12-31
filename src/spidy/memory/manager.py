"""3-Tier MemoryManager implementing MemoryInterface (Working + Episodic + Semantic)."""

from __future__ import annotations

import asyncio
from typing import Any

from spidy.brain.interfaces import MemoryInterface
from spidy.core.config import MemoryConfig
from spidy.memory.episodic import EpisodicMemory
from spidy.memory.semantic import SemanticMemory
from spidy.memory.working import WorkingMemory


class MemoryManager(MemoryInterface):
    """Unifies Working (RAM), Episodic (SQLite), and Semantic (ChromaDB/fallback) memory."""

    def __init__(
        self,
        *,
        config: MemoryConfig | None = None,
        working: WorkingMemory | None = None,
        episodic: EpisodicMemory | None = None,
        semantic: SemanticMemory | None = None,
    ) -> None:
        self._config = config or MemoryConfig()
        self._working = working or WorkingMemory(max_items=self._config.working_max_items)
        self._episodic = episodic or EpisodicMemory(self._config.resolved_db_path())
        self._semantic = semantic or SemanticMemory(
            chroma_dir=self._config.resolved_chroma_dir(),
            embedding_model=self._config.embedding_model,
            enabled=self._config.semantic_enabled,
        )

    @property
    def working(self) -> WorkingMemory:
        return self._working

    @property
    def episodic(self) -> EpisodicMemory:
        return self._episodic

    @property
    def semantic(self) -> SemanticMemory:
        return self._semantic

    async def store(self, key: str, value: Any, *, metadata: dict[str, Any] | None = None) -> None:
        """Persist a memory entry across Working, Episodic (SQLite), and Semantic tiers."""
        content = str(value)
        meta = dict(metadata or {})
        self._working.put(key, content, metadata=meta)
        await asyncio.to_thread(self._episodic.upsert_memory, key, content, metadata=meta)
        await asyncio.to_thread(self._semantic.upsert, key, content, metadata=meta)

    async def recall(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Recall the most relevant memories using Semantic vector search with SQLite keyword fallback."""
        semantic_hits = await asyncio.to_thread(self._semantic.query, query, top_k=top_k)
        if semantic_hits:
            return semantic_hits[:top_k]

        # Graceful degradation to SQLite keyword search + working memory
        sql_hits = await asyncio.to_thread(self._episodic.search_keywords, query, limit=top_k)
        seen_keys = {item["key"] for item in sql_hits}
        for item in self._working.search(query, limit=top_k):
            if item["key"] not in seen_keys and len(sql_hits) < top_k:
                sql_hits.append(item)
                seen_keys.add(item["key"])
        return sql_hits[:top_k]

    async def retrieve(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """MemoryInterface.retrieve delegates directly to recall()."""
        return await self.recall(query, top_k=limit)

    async def record_episode(
        self,
        *,
        session_id: str,
        user_utterance: str,
        intent: str,
        entities: dict[str, Any] | None = None,
        response: str,
    ) -> int:
        """Log a conversation turn into Working and Episodic SQLite memory."""
        self._working.add_turn(
            session_id,
            user_utterance=user_utterance,
            response=response,
            intent=intent,
        )
        return await asyncio.to_thread(
            self._episodic.log_episode,
            session_id=session_id,
            user_utterance=user_utterance,
            intent=intent,
            entities=entities,
            response=response,
        )

    async def delete(self, key: str) -> bool:
        w_del = self._working.delete(key)
        e_del = await asyncio.to_thread(self._episodic.delete_memory, key)
        s_del = await asyncio.to_thread(self._semantic.delete, key)
        return bool(w_del or e_del or s_del)

    async def clear(self) -> None:
        self._working.clear()
        await asyncio.to_thread(self._episodic.clear)
        await asyncio.to_thread(self._semantic.clear)
