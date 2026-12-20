"""Qdrant vector store for MemGraph long-term memory retrieval.

Supports:
- Automatic collection creation + payload indexing (`user_id`, `layer`, `emotion`,
  `status`, `importance`) for efficient filtered ANN search.
- Metadata filter pushdown & score threshold filtering.
- Point-level upsert, batch upsert, single/batch delete, and per-user wipe.
"""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from typing import Dict, Iterable, List, Optional, Tuple

from app.infra.database import external_infra_disabled

logger = logging.getLogger(__name__)


class QdrantMemoryVectorStore:
    """Qdrant client wrapper for filtered semantic memory search."""

    def __init__(self, url: Optional[str] = None, collection: Optional[str] = None):
        if external_infra_disabled():
            resolved_url = ""
        else:
            resolved_url = (url if url is not None else os.environ.get("QDRANT_URL", "")).strip()
        self.url = resolved_url
        self.collection = (
            collection or os.environ.get("QDRANT_COLLECTION", "memgraph_memory")
        ).strip()
        self.enabled = False
        self.error = ""
        self._client = None
        self._models = None
        self._vector_size: Optional[int] = None

        if not self.url:
            self.error = "QDRANT_URL not configured"
            return

        try:
            from qdrant_client import QdrantClient, models

            self._client = QdrantClient(url=self.url, timeout=3, check_compatibility=False)
            self._models = models
            self._client.get_collections()
            self.enabled = True
            logger.info("[Qdrant] Connected to %s (collection=%s)", self.url, self.collection)
        except Exception as exc:
            self.error = str(exc)
            logger.warning("[Qdrant] Unavailable, falling back to local vector search: %s", exc)

    def status(self) -> Dict:
        return {
            "enabled": self.enabled,
            "url": self.url,
            "collection": self.collection,
            "vector_size": self._vector_size,
            "error": self.error,
        }

    def upsert_memory(self, user_id: str, memory) -> bool:
        if not self.enabled or not getattr(memory, "embedding", None):
            return False
        if not self._ensure_collection(len(memory.embedding)):
            return False

        point_id = self._point_id(user_id, memory.id)
        payload = {
            "user_id": user_id,
            "memory_id": memory.id,
            "content": memory.content,
            "importance": float(memory.importance),
            "emotion": memory.emotion.value if hasattr(memory.emotion, "value") else str(memory.emotion),
            "category": memory.category.value if hasattr(memory.category, "value") else str(memory.category),
            "layer": int(getattr(memory, "layer", 3)),
            "status": str(getattr(memory, "status", "active")),
            "created_at": float(memory.created_at),
        }
        try:
            self._client.upsert(
                collection_name=self.collection,
                points=[
                    self._models.PointStruct(
                        id=point_id,
                        vector=memory.embedding,
                        payload=payload,
                    )
                ],
            )
            return True
        except Exception as exc:
            logger.warning("[Qdrant] upsert failed: %s", exc)
            return False

    def search(
        self,
        user_id: str,
        query_vector: List[float],
        limit: int = 20,
        emotion_filter: Optional[str] = None,
        min_importance: float = 0.0,
        layer_filter: Optional[int] = None,
        score_threshold: float = 0.15,
    ) -> List[Tuple[float, str]]:
        """Run payload-filtered vector search and return `(score, memory_id)` pairs."""
        if not self.enabled or not query_vector:
            return []
        if not self._ensure_collection(len(query_vector)):
            return []

        conditions = [
            self._models.FieldCondition(
                key="user_id",
                match=self._models.MatchValue(value=user_id),
            ),
            self._models.FieldCondition(
                key="status",
                match=self._models.MatchValue(value="active"),
            ),
        ]
        if emotion_filter:
            conditions.append(
                self._models.FieldCondition(
                    key="emotion",
                    match=self._models.MatchValue(value=emotion_filter),
                )
            )
        if min_importance > 0:
            conditions.append(
                self._models.FieldCondition(
                    key="importance",
                    range=self._models.Range(gte=float(min_importance)),
                )
            )
        if layer_filter is not None:
            conditions.append(
                self._models.FieldCondition(
                    key="layer",
                    match=self._models.MatchValue(value=int(layer_filter)),
                )
            )

        query_filter = self._models.Filter(must=conditions)
        try:
            if hasattr(self._client, "query_points"):
                result = self._client.query_points(
                    collection_name=self.collection,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
                hits = result.points
            else:
                hits = self._client.search(
                    collection_name=self.collection,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
        except Exception as exc:
            logger.warning("[Qdrant] search failed: %s", exc)
            return []

        results: List[Tuple[float, str]] = []
        for hit in hits:
            payload = getattr(hit, "payload", {}) or {}
            memory_id = payload.get("memory_id")
            score = float(getattr(hit, "score", 0.0) or 0.0)
            if memory_id:
                results.append((score, memory_id))
        return results

    def delete_memories(self, user_id: str, memory_ids: Iterable[str]) -> None:
        if not self.enabled:
            return
        ids = [self._point_id(user_id, mid) for mid in memory_ids]
        if not ids:
            return
        try:
            self._client.delete(
                collection_name=self.collection,
                points_selector=self._models.PointIdsList(points=ids),
            )
        except Exception as exc:
            logger.warning("[Qdrant] delete_memories failed: %s", exc)

    def delete_memory(self, user_id: str, memory_id: str) -> None:
        self.delete_memories(user_id, [memory_id])

    def delete_user(self, user_id: str) -> None:
        if not self.enabled:
            return
        try:
            selector = self._models.FilterSelector(
                filter=self._models.Filter(
                    must=[
                        self._models.FieldCondition(
                            key="user_id",
                            match=self._models.MatchValue(value=user_id),
                        )
                    ]
                )
            )
            self._client.delete(collection_name=self.collection, points_selector=selector)
        except Exception as exc:
            logger.warning("[Qdrant] delete_user failed: %s", exc)

    def _ensure_collection(self, vector_size: int) -> bool:
        if self._vector_size == vector_size:
            return True
        try:
            info = self._client.get_collection(self.collection)
            current_size = _extract_vector_size(info)
            if current_size and current_size != vector_size:
                self.error = f"collection vector size mismatch: {current_size} != {vector_size}"
                logger.warning("[Qdrant] %s", self.error)
                return False
            self._vector_size = vector_size
            return True
        except Exception:
            try:
                self._client.create_collection(
                    collection_name=self.collection,
                    vectors_config=self._models.VectorParams(
                        size=vector_size,
                        distance=self._models.Distance.COSINE,
                    ),
                )
                self._ensure_payload_indexes()
                self._vector_size = vector_size
                return True
            except Exception as exc:
                self.error = str(exc)
                logger.warning("[Qdrant] create_collection failed: %s", exc)
                return False

    def _ensure_payload_indexes(self) -> None:
        index_specs = [
            ("user_id", self._models.PayloadSchemaType.KEYWORD),
            ("status", self._models.PayloadSchemaType.KEYWORD),
            ("emotion", self._models.PayloadSchemaType.KEYWORD),
            ("layer", self._models.PayloadSchemaType.INTEGER),
            ("importance", self._models.PayloadSchemaType.FLOAT),
        ]
        for field_name, field_schema in index_specs:
            try:
                self._client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception:
                pass

    @staticmethod
    def _point_id(user_id: str, memory_id: str) -> str:
        digest = hashlib.md5(f"{user_id}:{memory_id}".encode("utf-8")).hexdigest()
        return str(uuid.UUID(digest))


def _extract_vector_size(collection_info) -> Optional[int]:
    try:
        vectors = collection_info.config.params.vectors
        if hasattr(vectors, "size"):
            return int(vectors.size)
        if isinstance(vectors, dict):
            first = next(iter(vectors.values()))
            return int(first.size)
    except Exception:
        return None
    return None
