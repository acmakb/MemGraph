"""Hybrid retrieval primitives: Chinese/English BM25, RRF fusion, and explainable Reranking."""

from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Silence noisy jieba initialization logs
try:
    import jieba

    jieba.setLogLevel(logging.WARNING)
    _JIEBA_AVAILABLE = True
except ImportError:
    jieba = None
    _JIEBA_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi

    _RANK_BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None
    _RANK_BM25_AVAILABLE = False

STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
        "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有",
        "看", "好", "自己", "这", "那", "吗", "呢", "啊", "吧", "呀", "嘛", "哈",
        "用户", "什么", "怎么", "哪个", "哪里", "什么时候", "为什么", "最近",
        "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "about", "what", "when", "where", "who",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    """Tokenize mixed Chinese/English text using jieba search mode + character bigrams."""
    if not text:
        return []
    tokens: List[str] = []
    for chunk in _TOKEN_RE.findall(text.lower()):
        if chunk.isascii():
            if len(chunk) >= 2 and chunk not in STOPWORDS:
                tokens.append(chunk)
        else:
            if _JIEBA_AVAILABLE and jieba is not None:
                words = list(jieba.cut_for_search(chunk))
                for w in words:
                    w = w.strip()
                    if len(w) >= 1 and w not in STOPWORDS:
                        tokens.append(w)
            else:
                # Fallback character unigrams + bigrams
                if len(chunk) <= 2:
                    if chunk not in STOPWORDS:
                        tokens.append(chunk)
                else:
                    for i in range(len(chunk) - 1):
                        bg = chunk[i : i + 2]
                        if bg not in STOPWORDS:
                            tokens.append(bg)
    return tokens


class BM25Retriever:
    """BM25Okapi sparse retriever over a user's candidate memories."""

    def __init__(self, docs: Sequence[Tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        """Build index from `(doc_id, text)` pairs."""
        self.doc_ids: List[str] = [doc_id for doc_id, _ in docs]
        self.tokenized_corpus: List[List[str]] = [tokenize(text) for _, text in docs]
        self.k1 = k1
        self.b = b
        self._bm25 = None
        if self.tokenized_corpus and _RANK_BM25_AVAILABLE and BM25Okapi is not None:
            self._bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b)
            # Apply Lucene IDF smoothing: ln(1 + (N - df + 0.5) / (df + 0.5))
            # Prevents zero/negative IDF when a new user only has 1-2 memories.
            n_docs = len(self.tokenized_corpus)
            df_map: Dict[str, int] = {}
            for doc in self.tokenized_corpus:
                for token in set(doc):
                    df_map[token] = df_map.get(token, 0) + 1
            self._bm25.idf = {
                token: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for token, df in df_map.items()
            }

    def search(self, query: str, limit: int = 20) -> List[Tuple[float, str]]:
        if not self.doc_ids:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        if self._bm25 is not None:
            raw_scores = self._bm25.get_scores(q_tokens)
            scored = [
                (float(score), self.doc_ids[idx])
                for idx, score in enumerate(raw_scores)
                if float(score) > 0.0
            ]
        else:
            scored = self._pure_python_bm25(q_tokens)

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]

    def _pure_python_bm25(self, q_tokens: List[str]) -> List[Tuple[float, str]]:
        n_docs = len(self.tokenized_corpus)
        avgdl = sum(len(doc) for doc in self.tokenized_corpus) / max(n_docs, 1)
        df: Dict[str, int] = {}
        for doc in self.tokenized_corpus:
            for t in set(doc):
                df[t] = df.get(t, 0) + 1

        results: List[Tuple[float, str]] = []
        for idx, doc in enumerate(self.tokenized_corpus):
            dl = len(doc)
            if dl == 0:
                continue
            tf_map: Dict[str, int] = {}
            for t in doc:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for q in q_tokens:
                tf = tf_map.get(q, 0)
                if tf == 0:
                    continue
                n_q = df.get(q, 0)
                idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(avgdl, 1.0))
                score += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
            if score > 0.0:
                results.append((score, self.doc_ids[idx]))
        return results


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion over multiple ranked document ID lists."""
    scores: Dict[str, float] = {}
    for list_idx, doc_ids in enumerate(ranked_lists):
        weight = weights[list_idx] if weights and list_idx < len(weights) else 1.0
        seen = set()
        for rank, doc_id in enumerate(doc_ids):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank + 1)
    return scores
