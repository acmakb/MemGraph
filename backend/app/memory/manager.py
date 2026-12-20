"""MemGraph Long-Term Cognitive Memory Manager.

Features:
- Normalized PostgreSQL/SQLite metadata persistence (no cross-process stale dict cache).
- Filtered Qdrant semantic search + Chinese-aware BM25 sparse search.
- Reciprocal Rank Fusion (RRF, k=60) + explainable multi-feature Reranking
  (RRF 0.50 + Layer-aware Ebbinghaus decay 0.20 + Emotion match 0.15 + Importance 0.10 + Layer 0.05).
- Semantic deduplication, layer-protected forgetting curve pruning (synced with DB & Qdrant),
  and Human-in-the-loop sensitive memory review queue persistence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv

from app.infra.database import DatabaseManager, external_infra_disabled
from app.infra.vector_store import QdrantMemoryVectorStore
from app.memory.layers import MemoryLayer
from app.memory.retriever import BM25Retriever, rrf_fuse

load_dotenv()

logger = logging.getLogger(__name__)


# ================================================================
# Enums & Data Models
# ================================================================


class EmotionType(Enum):
    HAPPY = "happy"
    SAD = "sad"
    ANXIOUS = "anxious"
    ANGRY = "angry"
    NEUTRAL = "neutral"
    EXCITED = "excited"
    FEARFUL = "fearful"
    GRATEFUL = "grateful"
    LONELY = "lonely"
    HOPEFUL = "hopeful"
    STRESSED = "stressed"
    RELIEVED = "relieved"

    @classmethod
    def from_string(cls, emotion: str) -> "EmotionType":
        raw = (emotion or "").strip().lower()
        mapping = {
            "开心": cls.HAPPY, "快乐": cls.HAPPY, "高兴": cls.HAPPY, "愉快": cls.HAPPY,
            "兴奋": cls.EXCITED, "激动": cls.EXCITED,
            "难过": cls.SAD, "悲伤": cls.SAD, "伤心": cls.SAD, "失落": cls.SAD, "沮丧": cls.SAD,
            "孤独": cls.LONELY,
            "焦虑": cls.ANXIOUS, "紧张": cls.ANXIOUS, "担忧": cls.ANXIOUS,
            "压力": cls.STRESSED, "害怕": cls.FEARFUL,
            "生气": cls.ANGRY, "愤怒": cls.ANGRY, "烦躁": cls.ANGRY,
            "感恩": cls.GRATEFUL, "感谢": cls.GRATEFUL, "谢谢": cls.GRATEFUL,
            "希望": cls.HOPEFUL, "期待": cls.HOPEFUL, "放心": cls.RELIEVED,
            "平静": cls.NEUTRAL, "一般": cls.NEUTRAL, "没事": cls.NEUTRAL,
            "happy": cls.HAPPY, "sad": cls.SAD, "anxious": cls.ANXIOUS, "angry": cls.ANGRY,
            "neutral": cls.NEUTRAL, "excited": cls.EXCITED, "fearful": cls.FEARFUL,
            "grateful": cls.GRATEFUL, "lonely": cls.LONELY, "hopeful": cls.HOPEFUL,
            "stressed": cls.STRESSED, "relieved": cls.RELIEVED,
        }
        return mapping.get(raw, cls.NEUTRAL)

    def to_emoji(self) -> str:
        emoji_map = {
            EmotionType.HAPPY: "😊", EmotionType.SAD: "😢", EmotionType.ANXIOUS: "😰",
            EmotionType.ANGRY: "😠", EmotionType.NEUTRAL: "😐", EmotionType.EXCITED: "🤩",
            EmotionType.FEARFUL: "😨", EmotionType.GRATEFUL: "🙏", EmotionType.LONELY: "😔",
            EmotionType.HOPEFUL: "🌟", EmotionType.STRESSED: "😫", EmotionType.RELIEVED: "😌",
        }
        return emoji_map.get(self, "😐")


class MemoryCategory(Enum):
    EMOTION = "emotion"
    FACT = "fact"
    RELATIONSHIP = "relationship"
    EVENT = "event"
    PREFERENCE = "preference"
    GOAL = "goal"
    CONCERN = "concern"

    @classmethod
    def from_string(cls, value: str) -> "MemoryCategory":
        raw = (value or "").strip().lower()
        for item in cls:
            if item.value == raw:
                return item
        return cls.FACT


@dataclass
class MemoryItem:
    """Single long-term memory entry."""

    id: str
    content: str
    emotion: EmotionType = EmotionType.NEUTRAL
    category: MemoryCategory = MemoryCategory.FACT
    importance: float = 0.5
    access_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    emotion_intensity: float = 0.5
    tags: List[str] = field(default_factory=list)
    is_consolidated: bool = False
    embedding: Optional[List[float]] = None
    layer: int = 3
    temporal_data: Dict = field(default_factory=dict)
    status: str = "active"
    superseded_by: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content,
            "emotion": self.emotion.value,
            "emotion_emoji": self.emotion.to_emoji(),
            "category": self.category.value,
            "importance": self.importance,
            "access_count": self.access_count,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "emotion_intensity": self.emotion_intensity,
            "tags": self.tags,
            "is_consolidated": self.is_consolidated,
            "layer": self.layer,
            "temporal_data": self.temporal_data,
            "status": self.status,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryItem":
        d = dict(data)
        d.pop("emotion_emoji", None)
        d["emotion"] = EmotionType.from_string(str(d.get("emotion", "neutral")))
        d["category"] = MemoryCategory.from_string(str(d.get("category", "fact")))
        d.setdefault("embedding", None)
        d.setdefault("layer", 3)
        d.setdefault("temporal_data", {})
        d.setdefault("status", "active")
        d.setdefault("superseded_by", None)
        return cls(**d)


# ================================================================
# Ebbinghaus Forgetting Curve
# ================================================================


class EbbinghausCurve:
    """Layer-aware Ebbinghaus forgetting curve: R = exp(-t / (S * 24 + 1))."""

    @staticmethod
    def retention_rate(
        created_at: float,
        last_accessed: float,
        importance: float,
        access_count: int,
        layer: int = 3,
    ) -> float:
        now = time.time()
        elapsed_hours = max(0.0, (now - (last_accessed or created_at)) / 3600.0)
        layer_multiplier = MemoryLayer(layer).get_forgetting_strength() if layer in (1, 2, 3) else 1.0
        base_strength = 0.3
        importance_factor = importance * 0.5
        review_factor = min(access_count * 0.15, 1.0)
        strength = (base_strength + importance_factor + review_factor) * layer_multiplier
        retention = math.exp(-elapsed_hours / (strength * 24.0 + 1.0))
        return max(0.0, min(1.0, retention))

    @staticmethod
    def should_consolidate(memory: MemoryItem, threshold: float = 0.3) -> bool:
        if memory.is_consolidated:
            return False
        retention = EbbinghausCurve.retention_rate(
            memory.created_at,
            memory.last_accessed,
            memory.importance,
            memory.access_count,
            memory.layer,
        )
        return retention < threshold

    @staticmethod
    def decay_importance(memory: MemoryItem) -> float:
        if memory.layer == int(MemoryLayer.CORE):
            return memory.importance
        retention = EbbinghausCurve.retention_rate(
            memory.created_at,
            memory.last_accessed,
            memory.importance,
            memory.access_count,
            memory.layer,
        )
        new_importance = memory.importance * retention * 0.8 + 0.1
        return max(0.0, min(1.0, round(new_importance, 4)))


# ================================================================
# Embedding Service
# ================================================================


class EmbeddingService:
    """OpenAI-compatible Embedding service (defaults to Zhipu embedding-3)."""

    def __init__(self, disable: bool = False):
        self._client = None
        self._model = ""
        if (
            disable
            or external_infra_disabled()
            or os.environ.get("MEMGRAPH_DISABLE_EMBEDDING") == "1"
        ):
            logger.info("[EmbeddingService] Disabled by environment; using sparse BM25 only")
            return
        try:
            from openai import OpenAI

            from app.core.model_config import EMBED_BASE_URL, EMBED_MODEL, resolve_embedding_api_key

            api_key = resolve_embedding_api_key()
            base_url = EMBED_BASE_URL.rsplit("/", 1)[0] if EMBED_BASE_URL.endswith("/embeddings") else EMBED_BASE_URL
            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=15.0)
            self._model = EMBED_MODEL
            logger.info("[EmbeddingService] Ready (model=%s)", EMBED_MODEL)
        except Exception as exc:
            logger.warning("[EmbeddingService] Unavailable, falling back to BM25: %s", exc)
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def get_embedding(self, text: str) -> Optional[List[float]]:
        if self._client is None or not text.strip():
            return None
        try:
            resp = self._client.embeddings.create(model=self._model, input=text)
            return list(resp.data[0].embedding)
        except Exception as exc:
            logger.warning("[EmbeddingService] get_embedding failed: %s", exc)
            return None

    def get_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        if self._client is None or not texts:
            return [None] * len(texts)
        try:
            resp = self._client.embeddings.create(model=self._model, input=texts)
            ordered = sorted(resp.data, key=lambda x: x.index)
            return [list(item.embedding) for item in ordered]
        except Exception as exc:
            logger.warning("[EmbeddingService] get_embeddings_batch failed: %s", exc)
            return [None] * len(texts)

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))


# ================================================================
# Rule-based Emotion & Importance Scorers (Fast Fallback)
# ================================================================


class EmotionAnalyzer:
    """Fast deterministic Chinese emotion analyzer with context-flip rules."""

    EMOTION_KEYWORDS = {
        EmotionType.HAPPY: [
            "开心", "快乐", "高兴", "愉快", "幸福", "满足", "太好了", "棒", "爽",
            "笑", "好玩", "有趣", "惊喜", "顺利", "成功",
        ],
        EmotionType.SAD: [
            "难过", "悲伤", "伤心", "失落", "沮丧", "哭", "痛苦", "绝望",
            "无奈", "失望", "心碎", "眼泪", "不开心", "郁闷", "低落",
            "失败", "挫败", "遗憾", "错过", "被拒", "碰壁", "落空",
        ],
        EmotionType.ANXIOUS: [
            "焦虑", "紧张", "担心", "害怕", "不安", "惶恐", "压力", "喘不过气",
            "忐忑", "忧虑", "发愁", "纠结", "失眠",
        ],
        EmotionType.ANGRY: [
            "生气", "愤怒", "恼火", "烦躁", "烦", "讨厌", "恨", "不爽", "发火", "暴躁",
        ],
        EmotionType.EXCITED: ["兴奋", "激动", "迫不及待", "振奋"],
        EmotionType.FEARFUL: ["害怕", "恐惧", "恐慌", "不敢", "畏惧"],
        EmotionType.GRATEFUL: ["感谢", "谢谢", "感恩", "感激", "多亏", "幸好"],
        EmotionType.LONELY: ["孤独", "寂寞", "孤单", "一个人", "没人陪", "冷落"],
        EmotionType.HOPEFUL: ["希望", "相信", "会好的", "期待", "目标"],
        EmotionType.STRESSED: ["压力", "累", "疲惫", "受不了", "崩溃", "撑不住", "加班", "考试", "deadline"],
        EmotionType.RELIEVED: ["放心", "安心", "松了一口气", "还好", "总算", "解脱"],
    }

    CONTEXT_FLIPS = [
        ("喜欢", ["没在一起", "不喜欢我", "拒绝", "没结果", "没回应", "单相思", "暗恋"], EmotionType.SAD),
        ("爱", ["不爱", "分手", "离开", "拒绝", "单相思", "没结果"], EmotionType.SAD),
        ("努力", ["失败", "没用", "白费", "不行", "被拒", "碰壁", "落空", "找不到"], EmotionType.SAD),
        ("期待", ["落空", "失望", "没实现", "泡汤", "没了"], EmotionType.SAD),
        ("希望", ["破灭", "没了", "失望", "落空"], EmotionType.SAD),
        ("成功", ["没成功", "不成功", "失败"], EmotionType.SAD),
    ]

    INTENSIFIERS = ["非常", "特别", "超级", "极其", "太", "真的很", "格外", "十分"]
    NEGATORS = ["不", "没", "别", "没有", "并非", "并不"]

    @classmethod
    def analyze(cls, text: str) -> Tuple[EmotionType, float]:
        for positive_kw, negative_contexts, flip_emotion in cls.CONTEXT_FLIPS:
            if positive_kw in text and any(ctx in text for ctx in negative_contexts):
                return flip_emotion, 0.65

        scores: Dict[EmotionType, float] = {}
        for emotion, keywords in cls.EMOTION_KEYWORDS.items():
            score = 0.0
            for kw in keywords:
                if kw in text:
                    score += 0.3
                    if any((ins + kw) in text or ins in text for ins in cls.INTENSIFIERS):
                        score += 0.2
                    if any((neg + kw) in text for neg in cls.NEGATORS):
                        score -= 0.2
            scores[emotion] = max(0.0, score)

        if not scores or max(scores.values()) == 0:
            return EmotionType.NEUTRAL, 0.0
        dominant = max(scores, key=lambda e: scores[e])
        return dominant, min(1.0, round(scores[dominant], 3))


class ImportanceScorer:
    INFO_INDICATORS = [
        "叫", "是", "喜欢", "讨厌", "工作", "住", "在", "有", "毕业于", "读研",
        "来自", "年龄", "岁", "职业", "专业", "兴趣", "实习", "项目", "目标",
        "家人", "朋友", "同事", "同学", "猫", "狗", "宠物",
    ]

    @classmethod
    def calculate(
        cls,
        content: str,
        emotion: EmotionType,
        emotion_intensity: float,
        access_count: int = 0,
    ) -> float:
        emotion_score = emotion_intensity * 0.4
        info_score = min(0.3, sum(0.05 for ind in cls.INFO_INDICATORS if ind in content))
        access_score = min(0.2, access_count * 0.04)
        length_score = min(0.1, len(content) / 200.0)
        return max(0.0, min(1.0, round(emotion_score + info_score + access_score + length_score, 3)))


# ================================================================
# Core MemoryManager
# ================================================================


class MemoryManager:
    """Stateless-cache, multi-process-safe cognitive memory manager."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        vector_store: Optional[QdrantMemoryVectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        db_path: str = "",
        use_external: Optional[bool] = None,
    ):
        if db is not None:
            self.db = db
        else:
            ext = (not bool(db_path)) if use_external is None else use_external
            self.db = DatabaseManager(sqlite_path=db_path, use_external=ext)
        self.vector_store = (
            vector_store
            if vector_store is not None
            else QdrantMemoryVectorStore(url="" if use_external is False else None)
        )
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService(disable=(use_external is False))
        )
        self.emotion_analyzer = EmotionAnalyzer()
        self.importance_scorer = ImportanceScorer()

    def _generate_id(self, content: str, user_id: str) -> str:
        raw = f"{user_id}:{content}:{time.time()}:{uuid.uuid4().hex[:6]}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]

    def _row_to_item(self, row) -> MemoryItem:
        tags = []
        temporal = {}
        try:
            tags = json.loads(row[10]) if row[10] else []
        except Exception:
            tags = []
        try:
            temporal = json.loads(row[11]) if row[11] else {}
        except Exception:
            temporal = {}
        return MemoryItem(
            id=row[0],
            content=row[2],
            emotion=EmotionType.from_string(row[3]),
            emotion_intensity=float(row[4]),
            category=MemoryCategory.from_string(row[5]),
            layer=int(row[6]),
            importance=float(row[7]),
            access_count=int(row[8]),
            is_consolidated=bool(row[9]),
            tags=tags,
            temporal_data=temporal,
            status=str(row[12]),
            created_at=float(row[13]),
            last_accessed=float(row[14]),
            superseded_by=row[15] if len(row) > 15 else None,
        )

    def list_memories(
        self,
        user_id: str,
        status: str = "active",
        emotion_filter: Optional[EmotionType] = None,
        min_importance: float = 0.0,
        layer_filter: Optional[int] = None,
    ) -> List[MemoryItem]:
        p = self.db.placeholder
        clauses = [f"user_id = {p}", f"status = {p}"]
        params: list = [user_id, status]

        if emotion_filter is not None:
            clauses.append(f"emotion = {p}")
            params.append(emotion_filter.value)
        if min_importance > 0.0:
            clauses.append(f"importance >= {p}")
            params.append(float(min_importance))
        if layer_filter is not None:
            clauses.append(f"layer = {p}")
            params.append(int(layer_filter))

        sql = (
            "SELECT id, user_id, content, emotion, emotion_intensity, category, layer, "
            "importance, access_count, is_consolidated, tags_json, temporal_json, status, "
            f"created_at, last_accessed, superseded_by FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC"
        )
        with self.db.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_item(r) for r in rows]

    def get_memory(self, user_id: str, memory_id: str) -> Optional[MemoryItem]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"""SELECT id, user_id, content, emotion, emotion_intensity, category, layer,
                           importance, access_count, is_consolidated, tags_json, temporal_json,
                           status, created_at, last_accessed, superseded_by
                    FROM memories WHERE user_id = {p} AND id = {p}""",
                (user_id, memory_id),
            ).fetchone()
        return self._row_to_item(row) if row else None

    def _load_local_embeddings(self, user_id: str) -> Dict[str, List[float]]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT memory_id, embedding_json FROM memory_embeddings_local WHERE user_id = {p}",
                (user_id,),
            ).fetchall()
        out: Dict[str, List[float]] = {}
        for mid, raw in rows:
            try:
                out[mid] = json.loads(raw)
            except Exception:
                pass
        return out

    def _save_local_embedding(self, user_id: str, memory_id: str, embedding: List[float]) -> None:
        now = time.time()
        raw = json.dumps(embedding)
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO memory_embeddings_local (memory_id, user_id, embedding_json, updated_at)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (memory_id) DO UPDATE SET embedding_json = EXCLUDED.embedding_json, updated_at = EXCLUDED.updated_at""",
                    (memory_id, user_id, raw, now),
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO memory_embeddings_local (memory_id, user_id, embedding_json, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (memory_id, user_id, raw, now),
                )

    def add_memory(
        self,
        user_id: str,
        content: str,
        category: MemoryCategory = MemoryCategory.FACT,
        emotion: Optional[EmotionType] = None,
        emotion_intensity: Optional[float] = None,
        importance: Optional[float] = None,
        temporal_data: Optional[Dict] = None,
        dedup_threshold: float = 0.92,
    ) -> MemoryItem:
        """Create and persist a memory (with deduplication & Qdrant vector sync)."""
        self.db.ensure_user(user_id)
        clean_content = content.strip()
        if emotion is None or emotion_intensity is None:
            auto_emotion, auto_intensity = self.emotion_analyzer.analyze(clean_content)
            emotion = emotion or auto_emotion
            emotion_intensity = emotion_intensity if emotion_intensity is not None else auto_intensity

        calc_importance = (
            float(importance)
            if importance is not None
            else self.importance_scorer.calculate(clean_content, emotion, emotion_intensity)
        )
        layer = int(MemoryLayer.from_importance(calc_importance, emotion_intensity))

        tags: List[str] = []
        for kw in self.importance_scorer.INFO_INDICATORS:
            if kw in clean_content:
                tags.append(kw)
        for keywords in self.emotion_analyzer.EMOTION_KEYWORDS.values():
            for kw in keywords:
                if kw in clean_content and kw not in tags:
                    tags.append(kw)
                    break
        tags = tags[:5]

        # Compute embedding first so we can check semantic duplicates
        embedding = self.embedding_service.get_embedding(clean_content)

        # Deduplication check (exact text or very high cosine similarity)
        duplicate = self._find_duplicate(user_id, clean_content, embedding, dedup_threshold)
        if duplicate is not None:
            duplicate.access_count += 1
            duplicate.last_accessed = time.time()
            duplicate.importance = min(1.0, max(duplicate.importance, calc_importance) + 0.05)
            duplicate.layer = min(duplicate.layer, layer)
            if temporal_data and not duplicate.temporal_data:
                duplicate.temporal_data = temporal_data
            self._persist_memory(user_id, duplicate)
            if embedding is not None:
                duplicate.embedding = embedding
                if self.vector_store.enabled:
                    self.vector_store.upsert_memory(user_id, duplicate)
                else:
                    self._save_local_embedding(user_id, duplicate.id, embedding)
            return duplicate

        now = time.time()
        memory = MemoryItem(
            id=self._generate_id(clean_content, user_id),
            content=clean_content,
            emotion=emotion,
            category=category,
            importance=calc_importance,
            emotion_intensity=emotion_intensity,
            created_at=now,
            last_accessed=now,
            tags=tags,
            layer=layer,
            temporal_data=temporal_data or {},
            embedding=embedding,
            status="active",
        )

        self._persist_memory(user_id, memory)

        if embedding is not None:
            if self.vector_store.enabled:
                self.vector_store.upsert_memory(user_id, memory)
            else:
                self._save_local_embedding(user_id, memory.id, embedding)

        # Trigger automatic forgetting-curve pruning periodically
        active_count = self._count_active_memories(user_id)
        if active_count > 60 and active_count % 15 == 0:
            pruned = self.prune_memories(user_id)
            if pruned:
                logger.info("[ForgettingCurve] Pruned %d low-retention memories for %s", len(pruned), user_id)

        return memory

    def _find_duplicate(
        self,
        user_id: str,
        content: str,
        embedding: Optional[List[float]],
        threshold: float,
    ) -> Optional[MemoryItem]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"""SELECT id, user_id, content, emotion, emotion_intensity, category, layer,
                           importance, access_count, is_consolidated, tags_json, temporal_json,
                           status, created_at, last_accessed
                    FROM memories WHERE user_id = {p} AND status = 'active' AND content = {p}""",
                (user_id, content),
            ).fetchone()
        if row:
            return self._row_to_item(row)

        if embedding is not None and self.vector_store.enabled:
            hits = self.vector_store.search(
                user_id=user_id,
                query_vector=embedding,
                limit=1,
                score_threshold=threshold,
            )
            if hits:
                _, existing_id = hits[0]
                return self.get_memory(user_id, existing_id)
        return None

    def _persist_memory(self, user_id: str, memory: MemoryItem) -> None:
        consolidated_val = bool(memory.is_consolidated) if self.db.is_postgres else int(memory.is_consolidated)
        payload = (
            memory.id,
            user_id,
            memory.content,
            memory.emotion.value,
            float(memory.emotion_intensity),
            memory.category.value,
            int(memory.layer),
            float(memory.importance),
            int(memory.access_count),
            consolidated_val,
            json.dumps(memory.tags, ensure_ascii=False),
            json.dumps(memory.temporal_data or {}, ensure_ascii=False),
            memory.status,
            memory.superseded_by,
            float(memory.created_at),
            float(memory.last_accessed),
        )
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO memories (
                           id, user_id, content, emotion, emotion_intensity, category, layer,
                           importance, access_count, is_consolidated, tags_json, temporal_json,
                           status, superseded_by, created_at, last_accessed
                       ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (id) DO UPDATE SET
                           content = EXCLUDED.content,
                           emotion = EXCLUDED.emotion,
                           emotion_intensity = EXCLUDED.emotion_intensity,
                           category = EXCLUDED.category,
                           layer = EXCLUDED.layer,
                           importance = EXCLUDED.importance,
                           access_count = EXCLUDED.access_count,
                           is_consolidated = EXCLUDED.is_consolidated,
                           tags_json = EXCLUDED.tags_json,
                           temporal_json = EXCLUDED.temporal_json,
                           status = EXCLUDED.status,
                           superseded_by = EXCLUDED.superseded_by,
                           last_accessed = EXCLUDED.last_accessed""",
                    payload,
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO memories (
                           id, user_id, content, emotion, emotion_intensity, category, layer,
                           importance, access_count, is_consolidated, tags_json, temporal_json,
                           status, superseded_by, created_at, last_accessed
                       ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    payload,
                )

    def reconcile_and_store_memory(
        self,
        user_id: str,
        content: str,
        category: MemoryCategory = MemoryCategory.FACT,
        emotion: Optional[EmotionType] = None,
        emotion_intensity: Optional[float] = None,
        importance: Optional[float] = None,
        temporal_data: Optional[Dict] = None,
        llm_client=None,
        knowledge_graph=None,
    ) -> Tuple[MemoryItem, str, Optional[str]]:
        """Memory evolution gate (`ADD` | `UPDATE` | `SUPERSEDE` | `NOOP`) with contradiction detection.

        Returns `(stored_memory, action, superseded_old_id)`.
        """
        clean_content = content.strip()
        similar_hits = self.search_memories_explained(
            user_id=user_id,
            query=clean_content,
            limit=3,
            mode="hybrid_rerank",
            adaptive_cutoff=False,
            update_access_stats=False,
        )

        # 1. Exact duplicate short-circuit
        for existing, _ in similar_hits:
            if existing.content.strip() == clean_content:
                mem = self.add_memory(
                    user_id=user_id,
                    content=clean_content,
                    category=category,
                    emotion=emotion,
                    emotion_intensity=emotion_intensity,
                    importance=importance,
                    temporal_data=temporal_data,
                )
                return mem, "NOOP", None

        # 2. Check for semantic contradiction / fact update against top similar memories
        target_old: Optional[MemoryItem] = None
        action = "ADD"
        merged_content = clean_content

        if similar_hits:
            # Deterministic contradiction fast-path for mutable user attributes
            mutable_groups = [
                ("location", ["住在", "搬到", "租住", "居住", "目前在", "现居"]),
                ("job", ["入职", "跳槽", "辞职", "实习", "就职", "工作在"]),
                ("relationship", ["单身", "分手", "女朋友", "男朋友", "结婚", "对象"]),
            ]
            for _, kws in mutable_groups:
                if any(k in clean_content for k in kws):
                    for existing, _ in similar_hits:
                        if any(k in existing.content for k in kws) and existing.content != clean_content:
                            target_old = existing
                            action = "SUPERSEDE"
                            break
                if target_old is not None:
                    break

            # Optional LLM contradiction / merge judge when top match is close
            if action == "ADD" and llm_client is not None:
                top_candidates = [
                    {"id": m.id, "content": m.content}
                    for m, sc in similar_hits[:3]
                    if float(sc.get("vector", 0.0)) >= 0.55 or float(sc.get("bm25", 0.0)) >= 0.45
                ]
                if top_candidates:
                    try:
                        from langchain_core.messages import HumanMessage

                        judge_prompt = (
                            "判断新记忆与已有记忆的关系，严格输出 JSON：\n"
                            f"新记忆：{clean_content}\n"
                            f"已有记忆：{json.dumps(top_candidates, ensure_ascii=False)}\n"
                            "action 可选：ADD(独立新事实) | UPDATE(补充细节，给 merged_content) | "
                            "SUPERSEDE(新事实推翻/更新旧事实，如搬家/换工作/状态变化) | NOOP(语义完全重复)。\n"
                            '输出格式：{"action":"ADD","target_id":null,"merged_content":""}'
                        )
                        raw = str(llm_client.invoke([HumanMessage(content=judge_prompt)]).content).strip()
                        if "```json" in raw:
                            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
                        elif "```" in raw:
                            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
                        verdict = json.loads(raw)
                        v_action = str(verdict.get("action", "ADD")).upper()
                        v_tid = verdict.get("target_id")
                        if v_action in ("UPDATE", "SUPERSEDE", "NOOP") and v_tid:
                            matched = next((m for m, _ in similar_hits if m.id == v_tid), None)
                            if matched is not None:
                                action = v_action
                                target_old = matched
                                if verdict.get("merged_content"):
                                    merged_content = str(verdict["merged_content"]).strip()
                    except Exception as exc:
                        logger.warning("[MemoryEvolution] LLM judge fallback to ADD: %s", exc)

        if action == "NOOP" and target_old is not None:
            target_old.access_count += 1
            target_old.last_accessed = time.time()
            self._persist_memory(user_id, target_old)
            return target_old, "NOOP", None

        if action == "UPDATE" and target_old is not None:
            target_old.content = merged_content or clean_content
            target_old.last_accessed = time.time()
            target_old.access_count += 1
            if temporal_data:
                target_old.temporal_data = temporal_data
            emb = self.embedding_service.get_embedding(target_old.content)
            if emb is not None:
                target_old.embedding = emb
                if self.vector_store.enabled:
                    self.vector_store.upsert_memory(user_id, target_old)
                else:
                    self._save_local_embedding(user_id, target_old.id, emb)
            self._persist_memory(user_id, target_old)
            return target_old, "UPDATE", None

        # ADD or SUPERSEDE: create new memory
        new_mem = self.add_memory(
            user_id=user_id,
            content=clean_content,
            category=category,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            importance=importance,
            temporal_data=temporal_data,
        )

        superseded_id = None
        if action == "SUPERSEDE" and target_old is not None and target_old.id != new_mem.id:
            target_old.status = "superseded"
            target_old.superseded_by = new_mem.id
            self._persist_memory(user_id, target_old)
            self.vector_store.delete_memory(user_id, target_old.id)
            if knowledge_graph is not None:
                knowledge_graph.mark_memory_superseded(user_id, target_old.id)
            superseded_id = target_old.id
            logger.info("[MemoryEvolution] Superseded %s -> %s", target_old.id, new_mem.id)

        return new_mem, action, superseded_id

    def list_superseded_memories(self, user_id: str) -> List[MemoryItem]:
        """Return historical superseded memories for cognitive evolution inspection."""
        return self.list_memories(user_id, status="superseded")

    def _count_active_memories(self, user_id: str) -> int:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT COUNT(id) FROM memories WHERE user_id = {p} AND status = 'active'",
                (user_id,),
            ).fetchone()
        return int(row[0]) if row else 0

    # ================================================================
    # Hybrid RAG Search (BM25 + Qdrant Vector + RRF + Reranking)
    # ================================================================

    def search_memories(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
        emotion_filter: Optional[EmotionType] = None,
        min_importance: float = 0.0,
        layer_filter: Optional[int] = None,
        queries: Optional[List[str]] = None,
        mode: str = "hybrid_rerank",
        graph_memory_ids: Optional[List[str]] = None,
        adaptive_cutoff: bool = False,
        update_access_stats: bool = True,
    ) -> List[MemoryItem]:
        """Run configurable retrieval (`bm25` | `vector` | `hybrid_rrf` | `hybrid_rerank` | `hybrid_rerank_cutoff`)."""
        ranked_with_scores = self.search_memories_explained(
            user_id=user_id,
            query=query,
            limit=limit,
            emotion_filter=emotion_filter,
            min_importance=min_importance,
            layer_filter=layer_filter,
            queries=queries,
            mode=mode,
            graph_memory_ids=graph_memory_ids,
            adaptive_cutoff=adaptive_cutoff,
            update_access_stats=update_access_stats,
        )
        return [item for item, _ in ranked_with_scores]

    def search_memories_explained(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
        emotion_filter: Optional[EmotionType] = None,
        min_importance: float = 0.0,
        layer_filter: Optional[int] = None,
        queries: Optional[List[str]] = None,
        mode: str = "hybrid_rerank",
        graph_memory_ids: Optional[List[str]] = None,
        adaptive_cutoff: bool = False,
        update_access_stats: bool = True,
    ) -> List[Tuple[MemoryItem, Dict]]:
        """3-Way Hybrid RAG (BM25 + Qdrant Vector + 2-Hop Graph) -> RRF -> Rerank -> Optional Adaptive Cutoff."""
        effective_cutoff = adaptive_cutoff or (mode == "hybrid_rerank_cutoff")
        effective_mode = "hybrid_rerank" if mode == "hybrid_rerank_cutoff" else mode

        memories = self.list_memories(
            user_id=user_id,
            status="active",
            emotion_filter=emotion_filter,
            min_importance=min_importance,
            layer_filter=layer_filter,
        )
        if not memories:
            return []

        memory_map: Dict[str, MemoryItem] = {m.id: m for m in memories}
        search_queries = [q.strip() for q in (queries or [query]) if q and q.strip()]
        if not search_queries:
            return []

        bm25_index = BM25Retriever([(m.id, m.content) for m in memories])
        local_embeddings: Optional[Dict[str, List[float]]] = None

        ranked_lists: List[List[str]] = []
        channel_weights: List[float] = []
        bm25_best: Dict[str, float] = {}
        vector_best: Dict[str, float] = {}
        graph_boost_ids = [mid for mid in (graph_memory_ids or []) if mid in memory_map]

        use_bm25 = effective_mode in ("bm25", "hybrid_rrf", "hybrid_rerank")
        use_vector = effective_mode in ("vector", "hybrid_rrf", "hybrid_rerank")

        for q_idx, q in enumerate(search_queries):
            q_weight = 1.0 if q_idx == 0 else 0.75

            if use_bm25:
                bm25_hits = bm25_index.search(q, limit=max(20, limit * 4))
                if bm25_hits:
                    ranked_lists.append([mid for _, mid in bm25_hits])
                    channel_weights.append(q_weight)
                    for score, mid in bm25_hits:
                        if score > bm25_best.get(mid, 0.0):
                            bm25_best[mid] = score

            if use_vector and self.embedding_service.enabled:
                if not self.vector_store.enabled and local_embeddings is None:
                    local_embeddings = self._ensure_local_embeddings(user_id, memories)
                vec_hits = self._vector_search(
                    user_id=user_id,
                    memory_map=memory_map,
                    query=q,
                    limit=max(20, limit * 4),
                    emotion_filter=emotion_filter,
                    min_importance=min_importance,
                    layer_filter=layer_filter,
                    local_embeddings=local_embeddings,
                )
                if vec_hits:
                    ranked_lists.append([mid for _, mid in vec_hits])
                    channel_weights.append(q_weight * 1.15)
                    for score, mid in vec_hits:
                        if score > vector_best.get(mid, 0.0):
                            vector_best[mid] = score

        # 3rd Channel: Knowledge Graph 2-Hop Neighborhood (complementary boost, never hijacks BM25+Vector)
        if graph_boost_ids and effective_mode in ("hybrid_rrf", "hybrid_rerank"):
            ranked_lists.append(graph_boost_ids)
            channel_weights.append(0.35)

        if not ranked_lists:
            return []

        if effective_mode == "bm25":
            ordered_ids = sorted(bm25_best.keys(), key=lambda mid: bm25_best[mid], reverse=True)
            selected = [
                (memory_map[mid], {"mode": "bm25", "bm25": round(bm25_best[mid], 4)})
                for mid in ordered_ids[:limit]
                if mid in memory_map
            ]
        elif effective_mode == "vector":
            ordered_ids = sorted(vector_best.keys(), key=lambda mid: vector_best[mid], reverse=True)
            selected = [
                (memory_map[mid], {"mode": "vector", "vector": round(vector_best[mid], 4)})
                for mid in ordered_ids[:limit]
                if mid in memory_map
            ]
        else:
            rrf_scores = rrf_fuse(ranked_lists, k=60, weights=channel_weights)
            candidates = [
                (score, memory_map[mid])
                for mid, score in rrf_scores.items()
                if mid in memory_map
            ]
            if effective_mode == "hybrid_rrf":
                candidates.sort(key=lambda x: x[0], reverse=True)
                selected = [
                    (
                        m,
                        {
                            "mode": "hybrid_rrf",
                            "rrf": round(score, 5),
                            "bm25": round(bm25_best.get(m.id, 0.0), 4),
                            "vector": round(vector_best.get(m.id, 0.0), 4),
                            "graph_hit": 1 if m.id in graph_boost_ids else 0,
                        },
                    )
                    for score, m in candidates[:limit]
                ]
            else:
                reranked = self._rerank(
                    candidates=candidates,
                    query=query,
                    bm25_scores=bm25_best,
                    vector_scores=vector_best,
                    graph_ids=set(graph_boost_ids),
                )
                top_candidates = reranked[:limit]
                if effective_cutoff and len(top_candidates) > 1:
                    selected = self._apply_adaptive_cutoff(top_candidates)
                else:
                    selected = top_candidates

        if update_access_stats and selected:
            now = time.time()
            p = self.db.placeholder
            with self.db.connection() as conn:
                for item, _ in selected:
                    item.access_count += 1
                    item.last_accessed = now
                    conn.execute(
                        f"UPDATE memories SET access_count = {p}, last_accessed = {p} WHERE id = {p} AND user_id = {p}",
                        (item.access_count, now, item.id, user_id),
                    )

        return selected

    @staticmethod
    def _apply_adaptive_cutoff(
        ranked: List[Tuple[MemoryItem, Dict]],
        min_relative_ratio: float = 0.86,
        min_absolute_final: float = 0.65,
        min_vector_ratio: float = 0.85,
    ) -> List[Tuple[MemoryItem, Dict]]:
        """Prune low-confidence tail candidates to maximize Context Precision without hurting Recall."""
        if len(ranked) <= 1:
            return ranked

        top_bd = ranked[0][1]
        top_final = float(top_bd.get("final", 0.0))
        top_vec = float(top_bd.get("vector", 0.0))
        top_bm25 = float(top_bd.get("bm25", 0.0))
        kept = [ranked[0]]

        for item, bd in ranked[1:]:
            score = float(bd.get("final", 0.0))
            vec = float(bd.get("vector", 0.0))
            bm25 = float(bd.get("bm25", 0.0))

            if score < min_absolute_final or score < top_final * min_relative_ratio:
                continue

            if top_vec > 0:
                # Dense embeddings active: require strong semantic similarity close to top-1
                if vec >= max(0.45, top_vec * min_vector_ratio):
                    kept.append((item, bd))
            elif top_bm25 > 0 and bm25 >= top_bm25 * 0.80:
                kept.append((item, bd))

        return kept

    def _ensure_local_embeddings(
        self, user_id: str, memories: List[MemoryItem]
    ) -> Dict[str, List[float]]:
        cached = self._load_local_embeddings(user_id)
        missing = [m for m in memories if m.id not in cached]
        if missing:
            embs = self.embedding_service.get_embeddings_batch([m.content for m in missing])
            for m, emb in zip(missing, embs):
                if emb is not None:
                    cached[m.id] = emb
                    self._save_local_embedding(user_id, m.id, emb)
        return cached

    def _vector_search(
        self,
        user_id: str,
        memory_map: Dict[str, MemoryItem],
        query: str,
        limit: int,
        emotion_filter: Optional[EmotionType],
        min_importance: float,
        layer_filter: Optional[int],
        local_embeddings: Optional[Dict[str, List[float]]],
    ) -> List[Tuple[float, str]]:
        q_vec = self.embedding_service.get_embedding(query)
        if q_vec is None:
            return []

        if self.vector_store.enabled:
            hits = self.vector_store.search(
                user_id=user_id,
                query_vector=q_vec,
                limit=limit,
                emotion_filter=emotion_filter.value if emotion_filter else None,
                min_importance=min_importance,
                layer_filter=layer_filter,
                score_threshold=0.15,
            )
            return [(score, mid) for score, mid in hits if mid in memory_map]

        if not local_embeddings:
            return []

        scored: List[Tuple[float, str]] = []
        for mid in memory_map:
            vec = local_embeddings.get(mid)
            if not vec:
                continue
            sim = EmbeddingService.cosine_similarity(q_vec, vec)
            if sim >= 0.15:
                scored.append((sim, mid))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]

    def _rerank(
        self,
        candidates: List[Tuple[float, MemoryItem]],
        query: str,
        bm25_scores: Optional[Dict[str, float]] = None,
        vector_scores: Optional[Dict[str, float]] = None,
        graph_ids: Optional[set] = None,
    ) -> List[Tuple[MemoryItem, Dict]]:
        now = time.time()
        query_emotion, _ = self.emotion_analyzer.analyze(query)
        graph_set = graph_ids or set()

        # Optional external Cross-Encoder / Reranker API (e.g. SiliconFlow BGE-Reranker-v2-M3 / Jina)
        external_scores = self._call_external_reranker(query, [m for _, m in candidates[:12]])

        rrf_vals = [c[0] for c in candidates]
        max_rrf = max(rrf_vals, default=1.0)
        min_rrf = min(rrf_vals, default=0.0)
        rrf_span = max_rrf - min_rrf

        max_bm25 = max((bm25_scores or {}).values(), default=0.0)
        max_vec = max((vector_scores or {}).values(), default=0.0)

        scored: List[Tuple[float, MemoryItem, Dict]] = []
        for rrf_score, memory in candidates:
            if len(candidates) == 1:
                norm_rrf = 1.0
            elif rrf_span > 1e-9:
                norm_rrf = (rrf_score - min_rrf) / rrf_span
            else:
                norm_rrf = 1.0

            norm_bm25 = ((bm25_scores or {}).get(memory.id, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            norm_vec = ((vector_scores or {}).get(memory.id, 0.0) / max_vec) if max_vec > 0 else 0.0
            if max_bm25 > 0 and max_vec > 0:
                channel_sim = 0.45 * norm_bm25 + 0.55 * norm_vec
            else:
                channel_sim = max(norm_bm25, norm_vec)

            if memory.id in external_scores:
                relevance_score = 0.55 * external_scores[memory.id] + 0.45 * (0.60 * norm_rrf + 0.40 * channel_sim)
            else:
                relevance_score = 0.60 * norm_rrf + 0.40 * channel_sim

            layer_enum = MemoryLayer(memory.layer) if memory.layer in (1, 2, 3) else MemoryLayer.REGULAR
            strength = layer_enum.get_forgetting_strength()
            elapsed_hours = max(0.0, (now - (memory.last_accessed or memory.created_at)) / 3600.0)
            time_score = math.exp(-elapsed_hours / (strength * 24.0 + 1.0))

            emotion_score = 0.0
            if query_emotion != EmotionType.NEUTRAL:
                if memory.emotion == query_emotion:
                    emotion_score = 1.0
                elif memory.emotion != EmotionType.NEUTRAL:
                    emotion_score = 0.25

            layer_weight = layer_enum.get_retrieval_weight()
            graph_bonus = 0.04 if memory.id in graph_set else 0.0

            final_score = min(
                1.0,
                relevance_score * 0.72
                + time_score * 0.12
                + emotion_score * 0.08
                + memory.importance * 0.05
                + layer_weight * 0.03
                + graph_bonus,
            )
            breakdown = {
                "mode": "hybrid_rerank",
                "final": round(final_score, 4),
                "relevance": round(relevance_score, 4),
                "rrf": round(norm_rrf, 4),
                "time_decay": round(time_score, 4),
                "emotion": round(emotion_score, 4),
                "importance": round(memory.importance, 4),
                "layer_weight": round(layer_weight, 4),
                "bm25": round((bm25_scores or {}).get(memory.id, 0.0), 4),
                "vector": round((vector_scores or {}).get(memory.id, 0.0), 4),
                "graph_hit": 1 if memory.id in graph_set else 0,
            }
            if memory.id in external_scores:
                breakdown["cross_encoder"] = round(external_scores[memory.id], 4)
            scored.append((final_score, memory, breakdown))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(m, bd) for _, m, bd in scored]

    @staticmethod
    def _call_external_reranker(query: str, memories: List[MemoryItem]) -> Dict[str, float]:
        """Optional Cross-Encoder Rerank API (e.g. SiliconFlow / Jina `/v1/rerank`)."""
        api_url = os.environ.get("MEMGRAPH_RERANK_API_URL", "").strip()
        api_key = os.environ.get("MEMGRAPH_RERANK_API_KEY", "").strip() or os.environ.get("SILICONFLOW_API_KEY", "").strip()
        model = os.environ.get("MEMGRAPH_RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip()
        if not api_url or not api_key or api_key.startswith("your_") or not memories:
            return {}
        try:
            import requests

            resp = requests.post(
                api_url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "query": query, "documents": [m.content for m in memories]},
                timeout=6.0,
            )
            if resp.status_code != 200:
                return {}
            data = resp.json()
            out: Dict[str, float] = {}
            for item in data.get("results", []):
                idx = int(item.get("index", -1))
                if 0 <= idx < len(memories):
                    out[memories[idx].id] = float(item.get("relevance_score", 0.0))
            return out
        except Exception as exc:
            logger.warning("[ExternalReranker] skipped: %s", exc)
            return {}

    # ================================================================
    # Memory Lifecycle Management (Layer / Consolidate / Prune / Delete)
    # ================================================================

    def update_memory_layer(self, user_id: str, memory_id: str, new_layer: int) -> Optional[MemoryItem]:
        if new_layer not in (1, 2, 3):
            raise ValueError("Invalid layer; must be 1, 2, or 3")
        memory = self.get_memory(user_id, memory_id)
        if not memory:
            return None
        memory.layer = new_layer
        self._persist_memory(user_id, memory)
        if self.vector_store.enabled:
            emb = self.embedding_service.get_embedding(memory.content)
            if emb:
                memory.embedding = emb
                self.vector_store.upsert_memory(user_id, memory)
        return memory

    def consolidate_memory(self, user_id: str, memory_id: str) -> bool:
        memory = self.get_memory(user_id, memory_id)
        if not memory:
            return False
        memory.is_consolidated = True
        memory.access_count += 1
        memory.last_accessed = time.time()
        memory.importance = min(1.0, memory.importance + 0.05)
        self._persist_memory(user_id, memory)
        return True

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        p = self.db.placeholder
        with self.db.connection() as conn:
            cur = conn.execute(
                f"DELETE FROM memories WHERE user_id = {p} AND id = {p}",
                (user_id, memory_id),
            )
            conn.execute(
                f"DELETE FROM memory_embeddings_local WHERE user_id = {p} AND memory_id = {p}",
                (user_id, memory_id),
            )
            deleted = cur.rowcount > 0
        if deleted:
            self.vector_store.delete_memory(user_id, memory_id)
        return deleted

    def prune_memories(self, user_id: str, threshold: float = 0.1) -> List[str]:
        """Apply forgetting decay and permanently remove low-value non-core memories from DB & Qdrant."""
        memories = self.list_memories(user_id, status="active")
        to_remove: List[str] = []
        updated_items: List[MemoryItem] = []

        for mem in memories:
            if mem.layer == int(MemoryLayer.CORE) or mem.is_consolidated:
                continue
            decayed = EbbinghausCurve.decay_importance(mem)
            if decayed < threshold:
                to_remove.append(mem.id)
            elif abs(decayed - mem.importance) > 1e-4:
                mem.importance = decayed
                updated_items.append(mem)

        p = self.db.placeholder
        with self.db.connection() as conn:
            for item in updated_items:
                conn.execute(
                    f"UPDATE memories SET importance = {p} WHERE id = {p} AND user_id = {p}",
                    (item.importance, item.id, user_id),
                )
            for mid in to_remove:
                conn.execute(
                    f"DELETE FROM memories WHERE id = {p} AND user_id = {p}",
                    (mid, user_id),
                )
                conn.execute(
                    f"DELETE FROM memory_embeddings_local WHERE memory_id = {p} AND user_id = {p}",
                    (mid, user_id),
                )

        if to_remove:
            self.vector_store.delete_memories(user_id, to_remove)
        return to_remove

    def delete_user_memories(self, user_id: str) -> None:
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(f"DELETE FROM memories WHERE user_id = {p}", (user_id,))
            conn.execute(f"DELETE FROM memory_embeddings_local WHERE user_id = {p}", (user_id,))
            conn.execute(f"DELETE FROM memory_reviews WHERE user_id = {p}", (user_id,))
        self.vector_store.delete_user(user_id)

    def get_memory_stats(self, user_id: str) -> Dict:
        memories = self.list_memories(user_id, status="active")
        if not memories:
            return {
                "total": 0,
                "emotion_distribution": {},
                "category_distribution": {},
                "layer_distribution": {"core": 0, "important": 0, "regular": 0},
                "avg_importance": 0.0,
                "consolidated_count": 0,
                "pending_reviews": len(self.list_pending_reviews(user_id)),
            }

        emotion_dist: Dict[str, int] = {}
        category_dist: Dict[str, int] = {}
        layer_dist = {"core": 0, "important": 0, "regular": 0}
        layer_names = {1: "core", 2: "important", 3: "regular"}
        imp_sum = 0.0

        for m in memories:
            emotion_dist[m.emotion.value] = emotion_dist.get(m.emotion.value, 0) + 1
            category_dist[m.category.value] = category_dist.get(m.category.value, 0) + 1
            layer_dist[layer_names.get(m.layer, "regular")] += 1
            imp_sum += m.importance

        return {
            "total": len(memories),
            "emotion_distribution": emotion_dist,
            "category_distribution": category_dist,
            "layer_distribution": layer_dist,
            "avg_importance": round(imp_sum / len(memories), 3),
            "consolidated_count": sum(1 for m in memories if m.is_consolidated),
            "pending_reviews": len(self.list_pending_reviews(user_id)),
        }

    def get_all_user_ids(self) -> List[str]:
        return self.db.list_users()

    # ================================================================
    # HITL Sensitive Memory Review Queue Persistence
    # ================================================================

    def create_pending_review(
        self,
        user_id: str,
        thread_id: str,
        candidate_content: str,
        reason: str,
        sensitivity_type: str = "privacy",
        category: MemoryCategory = MemoryCategory.FACT,
        emotion: EmotionType = EmotionType.NEUTRAL,
        emotion_intensity: float = 0.5,
        importance: float = 0.75,
        temporal_data: Optional[Dict] = None,
    ) -> Dict:
        self.db.ensure_user(user_id)
        review_id = f"rev_{uuid.uuid4().hex[:10]}"
        now = time.time()
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(
                f"""INSERT INTO memory_reviews (
                       id, user_id, thread_id, candidate_content, reason, sensitivity_type,
                       category, emotion, emotion_intensity, importance, temporal_json,
                       status, created_at, resolved_at
                   ) VALUES ({p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p})""",
                (
                    review_id,
                    user_id,
                    thread_id,
                    candidate_content.strip(),
                    reason,
                    sensitivity_type,
                    category.value,
                    emotion.value,
                    float(emotion_intensity),
                    float(importance),
                    json.dumps(temporal_data or {}, ensure_ascii=False),
                    "pending",
                    now,
                    None,
                ),
            )
        return {
            "id": review_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "candidate_content": candidate_content.strip(),
            "reason": reason,
            "sensitivity_type": sensitivity_type,
            "category": category.value,
            "emotion": emotion.value,
            "emotion_intensity": float(emotion_intensity),
            "importance": float(importance),
            "temporal_data": temporal_data or {},
            "status": "pending",
            "created_at": now,
        }

    def list_pending_reviews(self, user_id: str) -> List[Dict]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""SELECT id, user_id, thread_id, candidate_content, reason, sensitivity_type,
                           category, emotion, emotion_intensity, importance, temporal_json,
                           status, created_at, resolved_at
                    FROM memory_reviews
                    WHERE user_id = {p} AND status = 'pending'
                    ORDER BY created_at DESC""",
                (user_id,),
            ).fetchall()
        return [self._review_row_to_dict(r) for r in rows]

    def get_review(self, review_id: str) -> Optional[Dict]:
        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"""SELECT id, user_id, thread_id, candidate_content, reason, sensitivity_type,
                           category, emotion, emotion_intensity, importance, temporal_json,
                           status, created_at, resolved_at
                    FROM memory_reviews WHERE id = {p}""",
                (review_id,),
            ).fetchone()
        return self._review_row_to_dict(row) if row else None

    def mark_review_resolved(
        self, review_id: str, status: str, final_content: Optional[str] = None
    ) -> Optional[Dict]:
        now = time.time()
        p = self.db.placeholder
        with self.db.connection() as conn:
            if final_content is not None:
                conn.execute(
                    f"UPDATE memory_reviews SET status = {p}, candidate_content = {p}, resolved_at = {p} WHERE id = {p}",
                    (status, final_content.strip(), now, review_id),
                )
            else:
                conn.execute(
                    f"UPDATE memory_reviews SET status = {p}, resolved_at = {p} WHERE id = {p}",
                    (status, now, review_id),
                )
        return self.get_review(review_id)

    @staticmethod
    def _review_row_to_dict(r) -> Dict:
        try:
            temporal = json.loads(r[10]) if r[10] else {}
        except Exception:
            temporal = {}
        return {
            "id": r[0],
            "user_id": r[1],
            "thread_id": r[2],
            "candidate_content": r[3],
            "reason": r[4],
            "sensitivity_type": r[5],
            "category": r[6],
            "emotion": r[7],
            "emotion_intensity": float(r[8]),
            "importance": float(r[9]),
            "temporal_data": temporal,
            "status": r[11],
            "created_at": float(r[12]),
            "resolved_at": float(r[13]) if r[13] is not None else None,
        }

    def storage_status(self) -> Dict:
        return {
            "metadata": self.db.status(),
            "vector": self.vector_store.status(),
            "embedding": {
                "enabled": self.embedding_service.enabled,
                "model": self.embedding_service._model if self.embedding_service.enabled else "",
            },
        }
