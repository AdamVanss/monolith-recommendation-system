"""
Online Feature Joiner (Section 2.2.2 of the paper, Figure 5).

In production, the joiner is a Flink job that:
  1. Receives user action logs from Kafka (click, like, …)
  2. Receives feature records from a separate Kafka topic
  3. Joins them by a unique request_id
  4. Falls back to an on-disk KV store for delayed user actions

This module provides a Python simulation of that logic using:
  - An in-memory dict cache for recent feature records
  - A shelve-backed on-disk KV store for aged-out records
"""

from __future__ import annotations

import shelve
import tempfile
import time
from typing import Dict, Optional

from .data_stream import FeatureRecord, RecommendationExample, UserAction


class OnlineJoiner:
    """
    Joins feature records with user action logs.

    Parameters
    ----------
    in_memory_ttl : float
        Seconds a feature record lives in the in-memory cache before
        being moved to disk.
    on_disk_ttl : float
        Seconds a feature record lives on disk before being discarded.
    cache_max_size : int
        Maximum number of entries in the in-memory cache.
    """

    def __init__(
        self,
        in_memory_ttl: float = 300.0,
        on_disk_ttl: float = 3 * 24 * 3600.0,
        cache_max_size: int = 100_000,
    ) -> None:
        self._in_memory_ttl = in_memory_ttl
        self._on_disk_ttl = on_disk_ttl
        self._cache_max_size = cache_max_size

        # In-memory cache: request_id → (FeatureRecord, insert_time)
        self._cache: Dict[str, tuple] = {}

        # On-disk KV store (shelve)
        self._disk_file = tempfile.NamedTemporaryFile(suffix=".shelve", delete=False)
        self._disk: shelve.Shelf = shelve.open(self._disk_file.name)

        self._n_joined = 0
        self._n_cache_miss = 0
        self._n_disk_hit = 0
        self._n_dropped = 0

    # ------------------------------------------------------------------
    # Ingest feature records (from Feature Kafka)
    # ------------------------------------------------------------------

    def ingest_feature(self, record: FeatureRecord) -> None:
        """Store an incoming feature record, keyed by request_id."""
        now = time.time()
        self._evict_stale(now)

        if len(self._cache) >= self._cache_max_size:
            self._flush_oldest_to_disk()

        self._cache[record.request_id] = (record, now)

    # ------------------------------------------------------------------
    # Process user action logs (from Log Kafka)
    # ------------------------------------------------------------------

    def process_action(self, action: UserAction) -> Optional[RecommendationExample]:
        """
        Attempt to join *action* with its corresponding feature record.

        Returns a fully joined RecommendationExample, or None if the
        feature record has expired and cannot be found.
        """
        now = time.time()

        # 1. In-memory cache lookup
        entry = self._cache.get(action.request_id)
        if entry is not None:
            record, _ = entry
            del self._cache[action.request_id]
            self._n_joined += 1
            return self._make_example(record, action)

        # 2. On-disk KV store lookup
        self._n_cache_miss += 1
        disk_entry = self._disk.get(action.request_id)
        if disk_entry is not None:
            record, insert_time = disk_entry
            if now - insert_time <= self._on_disk_ttl:
                del self._disk[action.request_id]
                self._n_disk_hit += 1
                self._n_joined += 1
                return self._make_example(record, action)

        # 3. Not found anywhere — drop
        self._n_dropped += 1
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_example(
        self, record: FeatureRecord, action: UserAction
    ) -> RecommendationExample:
        return RecommendationExample(
            user_id=record.user_id,
            item_id=record.item_id,
            extra_feature_ids=record.extra_feature_ids,
            dense_features=record.dense_features,
            label=action.label,
            timestamp=action.timestamp,
        )

    def _evict_stale(self, now: float) -> None:
        """Move cache entries older than in_memory_ttl to disk."""
        to_evict = [
            rid
            for rid, (_, t) in self._cache.items()
            if now - t > self._in_memory_ttl
        ]
        for rid in to_evict:
            record, t = self._cache.pop(rid)
            self._disk[rid] = (record, t)

    def _flush_oldest_to_disk(self) -> None:
        """Flush the oldest cache entry to disk to make room."""
        if not self._cache:
            return
        oldest_rid = min(self._cache, key=lambda k: self._cache[k][1])
        record, t = self._cache.pop(oldest_rid)
        self._disk[oldest_rid] = (record, t)

    def close(self) -> None:
        self._disk.close()

    def stats(self) -> dict:
        return {
            "joined": self._n_joined,
            "cache_misses": self._n_cache_miss,
            "disk_hits": self._n_disk_hit,
            "dropped": self._n_dropped,
            "cache_size": len(self._cache),
        }
