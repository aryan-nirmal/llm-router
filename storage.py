from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from abc import ABC, abstractmethod
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEMANTIC_CACHE_THRESHOLD = 0.85

_CACHE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "are",
        "can",
        "could",
        "explain",
        "for",
        "give",
        "in",
        "is",
        "me",
        "of",
        "on",
        "please",
        "tell",
        "the",
        "to",
        "was",
        "were",
        "what",
        "whats",
        "who",
        "would",
        "you",
    }
)


def _tokenize_cache_prompt(text: str) -> list[str]:
    cleaned = text.lower().replace("'", "")
    tokens = re.findall(r"[a-z0-9_]+", cleaned)
    filtered = [t for t in tokens if t not in _CACHE_STOPWORDS]
    return filtered or tokens


def _tfidf_cosine_similarity(query: str, docs: list[str]) -> list[float]:
    """Compute TF-IDF cosine similarity between `query` and each prompt in `docs`."""
    if not docs:
        return []
    tokenized_docs = [_tokenize_cache_prompt(d) for d in docs]
    q_tokens = _tokenize_cache_prompt(query)
    if not q_tokens:
        return [0.0] * len(docs)

    all_docs = [q_tokens, *tokenized_docs]
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for toks in all_docs:
        df.update(set(toks))

    def vectorize(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        total = len(toks) or 1
        return {
            term: (count / total) * (math.log((1 + n_docs) / (1 + df[term])) + 1.0)
            for term, count in tf.items()
        }

    q_vec = vectorize(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    if q_norm == 0.0:
        return [0.0] * len(docs)

    scores: list[float] = []
    for d_toks in tokenized_docs:
        d_vec = vectorize(d_toks)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
        if d_norm == 0.0:
            scores.append(0.0)
            continue
        dot = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
        scores.append(dot / (q_norm * d_norm))
    return scores


def prompt_cache_key(prompt: str) -> str:
    digest = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
    return f"llm_router:v1:{digest}"


class CacheBackend(ABC):
    @abstractmethod
    def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve exact-match cached payload by key."""

    @abstractmethod
    def set(self, key: str, value: dict[str, Any]) -> None:
        """Store payload by key."""

    def get_semantic(
        self, prompt: str, threshold: float = SEMANTIC_CACHE_THRESHOLD
    ) -> dict[str, Any] | None:
        """Retrieve a semantically similar cached payload using TF-IDF cosine similarity."""
        return None


def _best_semantic_match(
    prompt: str,
    entries: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any] | None:
    candidates = [e for e in entries if e.get("prompt")]
    if not candidates:
        return None
    scores = _tfidf_cosine_similarity(prompt, [str(e["prompt"]) for e in candidates])
    best_idx, best_score = max(enumerate(scores), key=lambda item: item[1])
    if best_score >= threshold:
        return {**candidates[best_idx], "similarity": round(best_score, 4)}
    return None


class MemoryCache(CacheBackend):
    # Unbounded in-memory dict; swap for OrderedDict LRU or Redis if memory grows.
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        raw = self._store.get(key)
        return json.loads(raw) if raw is not None else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._store[key] = json.dumps(value)

    def get_semantic(
        self, prompt: str, threshold: float = SEMANTIC_CACHE_THRESHOLD
    ) -> dict[str, Any] | None:
        entries = [json.loads(raw) for raw in self._store.values()]
        return _best_semantic_match(prompt, entries, threshold)


class RedisCache(CacheBackend):
    _INDEX_KEY = "llm_router:v1:index"

    def __init__(self, redis_url: str, ttl_seconds: int = 3600) -> None:
        import redis

        self._client = redis.from_url(redis_url, decode_responses=True)
        self._ttl_seconds = ttl_seconds

    def get(self, key: str) -> dict[str, Any] | None:
        raw = self._client.get(key)
        return json.loads(raw) if raw is not None else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._client.set(key, json.dumps(value), ex=self._ttl_seconds)
        self._client.sadd(self._INDEX_KEY, key)

    def get_semantic(
        self, prompt: str, threshold: float = SEMANTIC_CACHE_THRESHOLD
    ) -> dict[str, Any] | None:
        keys = list(self._client.smembers(self._INDEX_KEY))
        if not keys:
            return None
        raw_values = self._client.mget(keys)
        entries = [json.loads(raw) for raw in raw_values if raw is not None]
        return _best_semantic_match(prompt, entries, threshold)


def create_cache(redis_url: str | None = None) -> CacheBackend:
    url = redis_url if redis_url is not None else os.environ.get("REDIS_URL", "").strip()
    if url:
        return RedisCache(url)
    return MemoryCache()


class RequestLogger:
    """SQLite request logger and stats aggregator."""

    def __init__(self, db_path: str | Path = "app.db") -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    routing_reason TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_inr REAL NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    fallback_used INTEGER NOT NULL
                )
                """
            )

    def log_request(
        self,
        *,
        prompt: str,
        model: str,
        routing_reason: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_inr: float,
        cache_hit: bool,
        fallback_used: bool,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        prompt_hash = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, prompt_hash, model, routing_reason,
                    input_tokens, output_tokens, latency_ms, cost_inr,
                    cache_hit, fallback_used
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    prompt_hash,
                    model,
                    routing_reason,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    cost_inr,
                    int(cache_hit),
                    int(fallback_used),
                ),
            )

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS request_count,
                    COALESCE(SUM(cost_inr), 0.0) AS total_cost_inr,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits
                FROM request_logs
                """
            ).fetchone()

            total = int(agg["request_count"])
            total_cost = round(float(agg["total_cost_inr"]), 6)
            cache_hits = int(agg["cache_hits"])
            cache_hit_rate = round(cache_hits / total, 4) if total else 0.0

            latencies = [
                float(row["latency_ms"])
                for row in conn.execute(
                    "SELECT latency_ms FROM request_logs ORDER BY latency_ms ASC"
                ).fetchall()
            ]
            if latencies:
                p95_idx = max(0, math.ceil(0.95 * len(latencies)) - 1)
                p95_latency_ms = round(latencies[p95_idx], 3)
            else:
                p95_latency_ms = 0.0

            model_rows = conn.execute(
                """
                SELECT
                    model,
                    COUNT(*) AS count,
                    COALESCE(SUM(cost_inr), 0.0) AS cost_inr
                FROM request_logs
                GROUP BY model
                ORDER BY count DESC, model ASC
                """
            ).fetchall()

        per_model_share: dict[str, dict[str, Any]] = {}
        for row in model_rows:
            count = int(row["count"])
            per_model_share[row["model"]] = {
                "count": count,
                "share": round(count / total, 4) if total else 0.0,
                "cost_inr": round(float(row["cost_inr"]), 6),
            }

        return {
            "request_count": total,
            "p95_latency_ms": p95_latency_ms,
            "total_cost_inr": total_cost,
            "cache_hit_rate": cache_hit_rate,
            "per_model_share": per_model_share,
        }
