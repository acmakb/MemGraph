"""GraphRAG Entity-Relation Memory Graph backed by PostgreSQL / SQLite.

Provides:
- Entity and relation triple persistence (`memory_entities`, `memory_relations`).
- Lightweight deterministic rule-based triple extractor fallback + LLM triple ingestion.
- 2-Hop BFS neighborhood traversal returning connected knowledge paths and linked
  `source_memory_id`s to participate in 3-way RRF Hybrid RAG (BM25 + Vector + Graph).
- Graph export payload (`nodes`, `edges`, `stats`) for interactive frontend visualization.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from app.infra.database import DatabaseManager
from app.memory.retriever import tokenize

ENTITY_TYPES = frozenset(
    {"user", "person", "organization", "location", "project", "preference", "skill", "event", "concept"}
)

_SELF_ALIASES = frozenset({"我", "本人", "自己", "user", "me", "i"})

# Deterministic fallback patterns so GraphRAG works even without LLM triple output
_RULE_TRIPLE_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(r"(?:用户|我)(?:在|住在|租住在|目前在)([\u4e00-\u9fffA-Za-z0-9]{2,12})(?:读研|读研究生|工作|实习|生活)?"), "位于", "location"),
    (re.compile(r"(?:用户|我)(?:毕业于|本科毕业于|就读于)([\u4e00-\u9fffA-Za-z0-9]{2,16})"), "就读于", "organization"),
    (re.compile(r"(?:用户|我)(?:喜欢|爱听|爱吃|偏好)([\u4e00-\u9fffA-Za-z0-9《》]{2,14})"), "喜欢", "preference"),
    (re.compile(r"(?:用户|我)(?:不吃|讨厌|不喜欢|害怕)([\u4e00-\u9fffA-Za-z0-9]{2,12})"), "排斥", "preference"),
    (re.compile(r"(?:用户|我)(?:养了一只|养了)(?:叫)?([\u4e00-\u9fffA-Za-z0-9]{1,8})(?:的)?(?:猫|狗|布偶猫|宠物)"), "饲养宠物", "concept"),
    (re.compile(r"(?:用户|我)(?:熟练掌握|擅长|常用)([A-Za-z0-9+#.-]{2,16})"), "擅长", "skill"),
    (re.compile(r"(?:朋友|好友|师兄|导师)([\u4e00-\u9fffA-Za-z]{1,6})在([\u4e00-\u9fffA-Za-z0-9]{2,12})"), "认识并就职", "person"),
]


def _normalize_entity(name: str) -> str:
    clean = (name or "").strip().strip("《》\"'“”()（）")
    if clean.lower() in _SELF_ALIASES:
        return "用户"
    return clean[:40]


def _entity_id(user_id: str, name: str) -> str:
    return f"ent_{hashlib.md5(f'{user_id}:{name}'.encode('utf-8')).hexdigest()[:12]}"


def _relation_id(user_id: str, src_id: str, rel: str, dst_id: str) -> str:
    return f"rel_{hashlib.md5(f'{user_id}:{src_id}:{rel}:{dst_id}'.encode('utf-8')).hexdigest()[:12]}"


def extract_triples_rule_based(text: str) -> List[Dict[str, str]]:
    """Fast regex-based triple extraction fallback when LLM triples are absent."""
    triples: List[Dict[str, str]] = []
    if not text:
        return triples

    # Handle friend-company 2-hop pattern specially: (用户)-[认识]->(人)-[就职于]->(公司)
    m_rel = re.search(r"(?:朋友|好友|师兄|同事)([\u4e00-\u9fffA-Za-z]{1,6})在([\u4e00-\u9fffA-Za-z0-9]{2,10})", text)
    if m_rel:
        person, org = m_rel.group(1), m_rel.group(2)
        triples.append({"source": "用户", "source_type": "user", "relation": "认识", "target": person, "target_type": "person"})
        triples.append({"source": person, "source_type": "person", "relation": "就职于", "target": org, "target_type": "organization"})

    for pattern, rel, target_type in _RULE_TRIPLE_PATTERNS[:-1]:
        match = pattern.search(text)
        if match:
            target = _normalize_entity(match.group(1))
            if len(target) >= 2 and target != "用户":
                triples.append(
                    {
                        "source": "用户",
                        "source_type": "user",
                        "relation": rel,
                        "target": target,
                        "target_type": target_type,
                    }
                )
    return triples[:6]


class KnowledgeGraphStore:
    """Persistent entity-relation memory graph with 2-hop BFS GraphRAG retrieval."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def upsert_entity(self, user_id: str, name: str, entity_type: str = "concept") -> str:
        norm = _normalize_entity(name)
        if not norm:
            return ""
        etype = entity_type if entity_type in ENTITY_TYPES else ("user" if norm == "用户" else "concept")
        eid = _entity_id(user_id, norm)
        now = time.time()
        with self.db.connection() as conn:
            if self.db.is_postgres:
                conn.execute(
                    """INSERT INTO memory_entities (id, user_id, name, entity_type, mention_count, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, 1, %s, %s)
                       ON CONFLICT (user_id, name) DO UPDATE SET
                         mention_count = memory_entities.mention_count + 1,
                         entity_type = CASE WHEN memory_entities.entity_type = 'concept' THEN EXCLUDED.entity_type ELSE memory_entities.entity_type END,
                         updated_at = EXCLUDED.updated_at""",
                    (eid, user_id, norm, etype, now, now),
                )
            else:
                existing = conn.execute(
                    "SELECT id, entity_type FROM memory_entities WHERE user_id = ? AND name = ?",
                    (user_id, norm),
                ).fetchone()
                if existing:
                    eid = existing[0]
                    next_type = etype if existing[1] == "concept" else existing[1]
                    conn.execute(
                        "UPDATE memory_entities SET mention_count = mention_count + 1, entity_type = ?, updated_at = ? WHERE id = ?",
                        (next_type, now, eid),
                    )
                else:
                    conn.execute(
                        """INSERT INTO memory_entities (id, user_id, name, entity_type, mention_count, created_at, updated_at)
                           VALUES (?, ?, ?, ?, 1, ?, ?)""",
                        (eid, user_id, norm, etype, now, now),
                    )
        return eid

    def upsert_triples(
        self,
        user_id: str,
        triples: List[Dict[str, Any]],
        source_memory_id: Optional[str] = None,
    ) -> int:
        """Persist entity-relation triples and link them to `source_memory_id`."""
        if not triples:
            return 0
        self.db.ensure_user(user_id)
        now = time.time()
        stored = 0

        for t in triples:
            src_name = _normalize_entity(str(t.get("source", "")))
            dst_name = _normalize_entity(str(t.get("target", "")))
            rel = str(t.get("relation", "")).strip()[:32]
            if not src_name or not dst_name or not rel or src_name == dst_name:
                continue

            src_type = str(t.get("source_type", "user" if src_name == "用户" else "concept"))
            dst_type = str(t.get("target_type", "concept"))
            conf = float(t.get("confidence", 0.85))

            src_id = self.upsert_entity(user_id, src_name, src_type)
            dst_id = self.upsert_entity(user_id, dst_name, dst_type)
            if not src_id or not dst_id:
                continue

            rid = _relation_id(user_id, src_id, rel, dst_id)
            with self.db.connection() as conn:
                if self.db.is_postgres:
                    conn.execute(
                        """INSERT INTO memory_relations (
                               id, user_id, source_entity_id, relation, target_entity_id,
                               source_memory_id, confidence, status, created_at, updated_at
                           ) VALUES (%s,%s,%s,%s,%s,%s,%s,'active',%s,%s)
                           ON CONFLICT (id) DO UPDATE SET
                               source_memory_id = COALESCE(EXCLUDED.source_memory_id, memory_relations.source_memory_id),
                               confidence = GREATEST(memory_relations.confidence, EXCLUDED.confidence),
                               status = 'active',
                               updated_at = EXCLUDED.updated_at""",
                        (rid, user_id, src_id, rel, dst_id, source_memory_id, conf, now, now),
                    )
                else:
                    conn.execute(
                        """INSERT OR REPLACE INTO memory_relations (
                               id, user_id, source_entity_id, relation, target_entity_id,
                               source_memory_id, confidence, status, created_at, updated_at
                           ) VALUES (?,?,?,?,?,?,?,'active',?,?)""",
                        (rid, user_id, src_id, rel, dst_id, source_memory_id, conf, now, now),
                    )
            stored += 1
        return stored

    def search_graph_context(
        self,
        user_id: str,
        query: str,
        max_hops: int = 2,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """Find seed entities matching `query` and perform N-hop BFS over active relations."""
        p = self.db.placeholder
        with self.db.connection() as conn:
            ent_rows = conn.execute(
                f"SELECT id, name, entity_type, mention_count FROM memory_entities WHERE user_id = {p}",
                (user_id,),
            ).fetchall()
            if not ent_rows:
                return {"seed_entities": [], "triples": [], "linked_memory_ids": [], "graph_context": ""}

            rel_rows = conn.execute(
                f"""SELECT id, source_entity_id, relation, target_entity_id, source_memory_id, confidence
                    FROM memory_relations WHERE user_id = {p} AND status = 'active'""",
                (user_id,),
            ).fetchall()

        if not rel_rows:
            return {"seed_entities": [], "triples": [], "linked_memory_ids": [], "graph_context": ""}

        entities = {
            r[0]: {"id": r[0], "name": r[1], "type": r[2], "mentions": int(r[3])}
            for r in ent_rows
        }

        # Build undirected adjacency list for multi-hop BFS
        adj: Dict[str, List[Tuple[str, Any]]] = {}
        for rel in rel_rows:
            rid, src, rel_label, dst, mem_id, conf = rel
            edge = {
                "id": rid,
                "source_id": src,
                "target_id": dst,
                "relation": rel_label,
                "source_memory_id": mem_id,
                "confidence": float(conf),
            }
            adj.setdefault(src, []).append((dst, edge))
            adj.setdefault(dst, []).append((src, edge))

        q_lower = query.lower()
        q_tokens = {t for t in tokenize(query) if len(t) >= 2}

        # Match specific named entities strictly (avoid noisy partial matches or generic verb floods)
        seed_ids: List[str] = []
        for eid, ent in entities.items():
            name = ent["name"]
            if name == "用户" or len(name) < 2:
                continue
            n_lower = name.lower()
            if n_lower in q_lower or n_lower in q_tokens:
                seed_ids.append(eid)

        # Match specific non-generic relation labels (e.g., "内推", "宠物", "导师")
        generic_relations = {"位于", "喜欢", "排斥", "就读于", "认识", "就职于", "擅长"}
        direct_edges: List[Dict[str, Any]] = []
        for rel in rel_rows:
            rel_label = rel[2].lower()
            if rel_label in generic_relations or len(rel_label) < 2:
                continue
            if rel_label in q_lower or rel_label in q_tokens:
                direct_edges.append(
                    {
                        "id": rel[0],
                        "source_id": rel[1],
                        "target_id": rel[3],
                        "relation": rel[2],
                        "source_memory_id": rel[4],
                        "confidence": float(rel[5]),
                    }
                )
                if rel[1] not in seed_ids and entities.get(rel[1], {}).get("name") != "用户":
                    seed_ids.append(rel[1])
                if rel[3] not in seed_ids and entities.get(rel[3], {}).get("name") != "用户":
                    seed_ids.append(rel[3])

        if not seed_ids and not direct_edges:
            return {"seed_entities": [], "triples": [], "linked_memory_ids": [], "graph_context": ""}

        # N-hop BFS expansion
        visited_nodes: Set[str] = set(seed_ids)
        collected_edges: Dict[str, Tuple[int, Dict[str, Any]]] = {e["id"]: (0, e) for e in direct_edges}
        queue: deque[Tuple[str, int]] = deque((sid, 0) for sid in seed_ids)

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for neighbor, edge in adj.get(curr, []):
                prev = collected_edges.get(edge["id"])
                if prev is None or (depth + 1) < prev[0]:
                    collected_edges[edge["id"]] = (depth + 1, edge)
                if neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    # Don't fan out across hub '用户' beyond hop 1 to prevent noisy global pull
                    if entities.get(neighbor, {}).get("name") != "用户":
                        queue.append((neighbor, depth + 1))

        ranked_edges = sorted(
            collected_edges.values(),
            key=lambda pair: (pair[0], -pair[1]["confidence"]),
        )[:limit]

        triples_out: List[Dict[str, Any]] = []
        linked_memory_ids: List[str] = []
        seen_mids: Set[str] = set()
        for hop, edge in ranked_edges:
            s_ent = entities.get(edge["source_id"])
            t_ent = entities.get(edge["target_id"])
            if not s_ent or not t_ent:
                continue
            triples_out.append(
                {
                    "source": s_ent["name"],
                    "relation": edge["relation"],
                    "target": t_ent["name"],
                    "hop": hop,
                    "source_memory_id": edge["source_memory_id"],
                }
            )
            mid = edge["source_memory_id"]
            if mid and mid not in seen_mids:
                seen_mids.add(mid)
                linked_memory_ids.append(mid)

        graph_lines = [
            f"- ({t['source']}) -[{t['relation']}]-> ({t['target']})" for t in triples_out
        ]
        return {
            "seed_entities": [entities[sid]["name"] for sid in seed_ids if sid in entities],
            "triples": triples_out,
            "linked_memory_ids": linked_memory_ids,
            "graph_context": "\n".join(graph_lines),
        }

    def get_user_graph(self, user_id: str, limit_nodes: int = 80) -> Dict[str, Any]:
        """Export entity nodes and relation edges for interactive UI graph visualization."""
        p = self.db.placeholder
        with self.db.connection() as conn:
            ent_rows = conn.execute(
                f"""SELECT id, name, entity_type, mention_count, updated_at
                    FROM memory_entities WHERE user_id = {p}
                    ORDER BY mention_count DESC LIMIT {p}""",
                (user_id, int(limit_nodes)),
            ).fetchall()
            node_ids = {r[0] for r in ent_rows}
            rel_rows = conn.execute(
                f"""SELECT id, source_entity_id, relation, target_entity_id, source_memory_id, confidence, updated_at
                    FROM memory_relations WHERE user_id = {p} AND status = 'active'
                    ORDER BY updated_at DESC""",
                (user_id,),
            ).fetchall()

        nodes = [
            {
                "id": r[0],
                "name": r[1],
                "type": r[2],
                "mentions": int(r[3]),
                "updated_at": float(r[4]),
            }
            for r in ent_rows
        ]
        edges = [
            {
                "id": r[0],
                "source": r[1],
                "relation": r[2],
                "target": r[3],
                "source_memory_id": r[4],
                "confidence": float(r[5]),
                "updated_at": float(r[6]),
            }
            for r in rel_rows
            if r[1] in node_ids and r[3] in node_ids
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {"node_count": len(nodes), "edge_count": len(edges)},
        }

    def mark_memory_superseded(self, user_id: str, old_memory_id: str) -> None:
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE memory_relations SET status = 'superseded', updated_at = {p} WHERE user_id = {p} AND source_memory_id = {p}",
                (time.time(), user_id, old_memory_id),
            )

    def delete_user_graph(self, user_id: str) -> None:
        p = self.db.placeholder
        with self.db.connection() as conn:
            conn.execute(f"DELETE FROM memory_relations WHERE user_id = {p}", (user_id,))
            conn.execute(f"DELETE FROM memory_entities WHERE user_id = {p}", (user_id,))
