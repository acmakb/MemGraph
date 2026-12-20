"""Structured User Profile module backed by PostgreSQL/SQLite + Redis cache."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.infra.database import DatabaseManager
from app.infra.redis_cache import RedisCache

logger = logging.getLogger(__name__)

ALLOWED_PROFILE_SECTIONS = frozenset(
    {"identity", "preferences", "relationships", "emotional_profile"}
)


@dataclass
class UserProfile:
    """Structured long-term user profile card."""

    user_id: str
    identity: Dict[str, Any] = field(default_factory=dict)
    preferences: Dict[str, Any] = field(default_factory=dict)
    relationships: Dict[str, Any] = field(default_factory=dict)
    emotional_profile: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "identity": self.identity,
            "preferences": self.preferences,
            "relationships": self.relationships,
            "emotional_profile": self.emotional_profile,
        }

    def to_cache_dict(self) -> Dict[str, Any]:
        d = self.to_dict()
        d["created_at"] = self.created_at
        d["updated_at"] = self.updated_at
        d["version"] = self.version
        return d

    @classmethod
    def from_dict(cls, user_id: str, data: Dict[str, Any]) -> "UserProfile":
        return cls(
            user_id=user_id,
            identity=dict(data.get("identity") or {}),
            preferences=dict(data.get("preferences") or {}),
            relationships=dict(data.get("relationships") or {}),
            emotional_profile=dict(data.get("emotional_profile") or {}),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            version=int(data.get("version", 1)),
        )

    def to_prompt_context(self) -> str:
        parts: List[str] = []
        if self.identity.get("name"):
            parts.append(f"姓名：{self.identity['name']}")
        if self.identity.get("age"):
            parts.append(f"{self.identity['age']}岁")
        if self.identity.get("occupation"):
            parts.append(f"职业/身份：{self.identity['occupation']}")
        if self.identity.get("location"):
            parts.append(f"所在城市：{self.identity['location']}")
        if self.identity.get("education"):
            parts.append(f"学历/专业：{self.identity['education']}")

        hobbies = self.preferences.get("hobbies")
        if isinstance(hobbies, list) and hobbies:
            parts.append(f"兴趣偏好：{'、'.join(str(h) for h in hobbies[:5])}")

        goals = self.preferences.get("goals")
        if isinstance(goals, list) and goals:
            parts.append(f"目标：{'、'.join(str(g) for g in goals[:3])}")

        if self.emotional_profile.get("recent_mood_trend"):
            parts.append(f"近期状态：{self.emotional_profile['recent_mood_trend']}")

        if not parts:
            return ""
        return "用户结构化档案：" + "；".join(parts) + "。"


class ProfileManager:
    """Thread-safe & multi-process consistent user profile store."""

    def __init__(
        self,
        db_path: str = "",
        db: Optional[DatabaseManager] = None,
        cache: Optional[RedisCache] = None,
        use_external: Optional[bool] = None,
    ):
        if db is not None:
            self.db = db
        else:
            ext = (not bool(db_path)) if use_external is None else use_external
            self.db = DatabaseManager(sqlite_path=db_path, use_external=ext)
        self.cache = cache

    def get_profile(self, user_id: str) -> Optional[UserProfile]:
        cache_key = f"profile:{user_id}"
        if self.cache is not None:
            cached = self.cache.get_json(cache_key)
            if isinstance(cached, dict):
                return UserProfile.from_dict(user_id, cached)

        p = self.db.placeholder
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT profile_data, created_at, updated_at, version FROM user_profiles WHERE user_id = {p}",
                (user_id,),
            ).fetchone()
        if not row:
            return None

        data = json.loads(row[0])
        data["created_at"] = float(row[1])
        data["updated_at"] = float(row[2])
        data["version"] = int(row[3])
        profile = UserProfile.from_dict(user_id, data)
        if self.cache is not None:
            self.cache.set_json(cache_key, profile.to_cache_dict(), ttl=300)
        return profile

    def save_profile(self, profile: UserProfile) -> UserProfile:
        profile.updated_at = time.time()
        self.db.ensure_user(profile.user_id)
        payload = (
            profile.user_id,
            json.dumps(profile.to_dict(), ensure_ascii=False),
            profile.created_at,
            profile.updated_at,
            profile.version,
        )
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO user_profiles
                       (user_id, profile_data, created_at, updated_at, version)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (user_id) DO UPDATE SET
                         profile_data = EXCLUDED.profile_data,
                         updated_at = EXCLUDED.updated_at,
                         version = EXCLUDED.version""",
                    payload,
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO user_profiles
                       (user_id, profile_data, created_at, updated_at, version)
                       VALUES (?, ?, ?, ?, ?)""",
                    payload,
                )

        if self.cache is not None:
            self.cache.set_json(f"profile:{profile.user_id}", profile.to_cache_dict(), ttl=300)
        return profile

    def update_sections(self, user_id: str, updates: Dict[str, Any]) -> tuple[UserProfile, List[str]]:
        """Safely merge top-level whitelisted profile sections."""
        profile = self.get_profile(user_id) or UserProfile(user_id=user_id)
        updated_fields: List[str] = []

        for key, value in updates.items():
            if "." in key:
                updated_fields.extend(apply_dotted_patch(profile, {key: value}))
            elif key in ALLOWED_PROFILE_SECTIONS and isinstance(value, dict):
                current_section = getattr(profile, key)
                merged = {**current_section, **value}
                if merged != current_section:
                    setattr(profile, key, merged)
                    updated_fields.append(key)

        if updated_fields:
            profile.version += 1
            self.save_profile(profile)
        return profile, updated_fields

    def storage_status(self) -> dict:
        return self.db.status()

    def close(self) -> None:
        # Pool lifecycle is owned by DatabaseManager in server lifespan.
        pass


def apply_dotted_patch(profile: UserProfile, patch: Dict[str, Any]) -> List[str]:
    """Apply dotted field paths (e.g. `identity.name`, `preferences.hobbies`) safely."""
    updated_fields: List[str] = []
    for field_path, value in (patch or {}).items():
        if value is None or value == "" or value == []:
            continue
        parts = field_path.split(".")
        if len(parts) == 2:
            section, key = parts
            if section not in ALLOWED_PROFILE_SECTIONS:
                continue
            target = getattr(profile, section)
            if isinstance(target.get(key), list) and isinstance(value, list):
                merged = list(dict.fromkeys([*target[key], *value]))
                if merged != target[key]:
                    target[key] = merged
                    updated_fields.append(field_path)
            elif target.get(key) != value:
                target[key] = value
                updated_fields.append(field_path)
        elif len(parts) == 3:
            section, subsection, key = parts
            if section not in {"relationships", "emotional_profile"}:
                continue
            target = getattr(profile, section)
            if subsection not in target or not isinstance(target[subsection], dict):
                target[subsection] = {}
            if target[subsection].get(key) != value:
                target[subsection][key] = value
                updated_fields.append(field_path)
    return updated_fields


def rule_based_profile_patch(user_msg: str) -> Dict[str, Any]:
    """Lightweight deterministic fallback extractor for identity fields."""
    patch: Dict[str, Any] = {}
    if "我叫" in user_msg:
        candidate = user_msg.split("我叫", 1)[1].split("，")[0].split("。")[0].split()[0].strip()
        if 1 <= len(candidate) <= 12:
            patch["identity.name"] = candidate
    if "我今年" in user_msg and "岁" in user_msg:
        raw_age = user_msg.split("我今年", 1)[1].split("岁", 1)[0].strip()
        if raw_age.isdigit():
            patch["identity.age"] = int(raw_age)
    return patch
