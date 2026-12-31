"""Tier 3: Semantic Memory using lazy ChromaDB + sentence-transformers with graceful fallback."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from loguru import logger


class SemanticMemory:
    """Local vector similarity memory backed by ChromaDB and all-MiniLM-L6-v2.

    If chromadb or sentence-transformers are not installed, `is_available` stays
    False and MemoryManager automatically degrades to SQLite keyword search.
    """

    def __init__(
        self,
        *,
        chroma_dir: Path | str,
        embedding_model: str = "all-MiniLM-L6-v2",
        collection_name: str = "spidy_semantic_memory",
        enabled: bool = True,
    ) -> None:
        self._chroma_dir = Path(chroma_dir)
        self._embedding_model = embedding_model
        self._collection_name = collection_name
        self._enabled = enabled
        self._client: Any = None
        self._collection: Any = None
        self._embedder: Any = None
        self._available = False
        self._load_attempted = False

    @property
    def is_available(self) -> bool:
        return self._available

    def load(self) -> bool:
        """Lazily initialize ChromaDB + SentenceTransformer. Returns False gracefully if missing."""
        if self._available:
            return True
        if not self._enabled or self._load_attempted:
            return False
        self._load_attempted = True

        try:
            chromadb = importlib.import_module("chromadb")
            st_mod = importlib.import_module("sentence_transformers")
            st_cls = getattr(st_mod, "SentenceTransformer")

            self._chroma_dir.mkdir(parents=True, exist_ok=True)
            self._embedder = st_cls(self._embedding_model)
            self._client = chromadb.PersistentClient(path=str(self._chroma_dir))
            self._collection = self._client.get_or_create_collection(name=self._collection_name)
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="memory").debug(
                "ChromaDB/sentence-transformers unavailable; degrading semantic memory to SQLite keyword search: {}",
                exc,
            )
            self._available = False
            return False

    def upsert(self, key: str, content: str, *, metadata: dict[str, Any] | None = None) -> bool:
        if not self.load() or self._collection is None or self._embedder is None:
            return False
        try:
            vec = self._embedder.encode([content])
            embedding = vec[0].tolist() if hasattr(vec[0], "tolist") else list(vec[0])
            clean_meta = {
                str(k): (v if isinstance(v, (str, int, float, bool)) else str(v))
                for k, v in (metadata or {}).items()
            }
            self._collection.upsert(
                ids=[key],
                documents=[content],
                embeddings=[embedding],
                metadatas=[clean_meta] if clean_meta else None,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="memory").debug("Semantic upsert failed: {}", exc)
            return False

    def query(self, query_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        if not query_text.strip() or not self.load() or self._collection is None:
            return []
        try:
            vec = self._embedder.encode([query_text])
            embedding = vec[0].tolist() if hasattr(vec[0], "tolist") else list(vec[0])
            res = self._collection.query(query_embeddings=[embedding], n_results=top_k)
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            out: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(ids):
                out.append(
                    {
                        "key": str(doc_id),
                        "content": str(docs[idx]) if idx < len(docs) else "",
                        "metadata": metas[idx] if idx < len(metas) and metas[idx] else {},
                        "distance": float(dists[idx]) if idx < len(dists) else 0.0,
                        "tier": "semantic",
                    }
                )
            return out
        except Exception as exc:  # noqa: BLE001
            logger.bind(module="memory").debug("Semantic query failed: {}", exc)
            return []

    def delete(self, key: str) -> bool:
        if not self._available or self._collection is None:
            return False
        try:
            self._collection.delete(ids=[key])
            return True
        except Exception:  # noqa: BLE001
            return False

    def clear(self) -> None:
        if not self._available or self._client is None:
            return
        try:
            self._client.delete_collection(name=self._collection_name)
            self._collection = self._client.get_or_create_collection(name=self._collection_name)
        except Exception:  # noqa: BLE001
            pass
