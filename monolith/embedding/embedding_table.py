"""
Collisionless Embedding Table (Section 2.1 of the paper).

Combines:
  - CuckooHashMap for collision-free storage of (feature_id → embedding).
  - FrequencyFilter to block low-frequency IDs from being admitted.
  - BloomFilter as a second probabilistic admission gate.
  - TTL-based expiry to evict stale IDs from distant history.

Embeddings are stored as numpy float32 arrays and are initialised with a
small random uniform distribution on first admission.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .cuckoo_hash import CuckooHashMap
from .filters import BloomFilter, FrequencyFilter


class EmbeddingEntry:
    """Lightweight container for one embedding vector + metadata."""

    __slots__ = ("vector", "last_access", "grad_accum", "update_count")

    def __init__(self, vector: np.ndarray) -> None:
        self.vector = vector
        self.last_access: float = time.time()
        # Accumulated squared gradients for Adagrad-style updates
        self.grad_accum: np.ndarray = np.ones_like(vector) * 1e-8
        self.update_count: int = 0

    def touch(self) -> None:
        self.last_access = time.time()


class CollisionlessEmbeddingTable:
    """
    A dynamically-sized, collision-free embedding table.

    Parameters
    ----------
    embedding_dim : int
        Dimension of each embedding vector.
    freq_threshold : int
        Minimum occurrences before an ID is admitted (0 = admit all).
    use_bloom_filter : bool
        Whether to apply a Bloom filter as a second admission gate.
    bloom_expected_items : int
        Expected cardinality used to size the Bloom filter.
    bloom_fpr : float
        Target false-positive rate for the Bloom filter.
    ttl_seconds : float or None
        IDs not accessed within this window are evicted.  None = no expiry.
    init_scale : float
        Scale for random uniform initialisation of embeddings.
    cuckoo_capacity : int
        Initial per-table capacity of the underlying CuckooHashMap.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        freq_threshold: int = 5,
        use_bloom_filter: bool = True,
        bloom_expected_items: int = 500_000,
        bloom_fpr: float = 0.01,
        ttl_seconds: Optional[float] = 7 * 24 * 3600,  # 7 days default
        init_scale: float = 0.01,
        cuckoo_capacity: int = 1024,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.ttl_seconds = ttl_seconds
        self._init_scale = init_scale

        self._table = CuckooHashMap(capacity=cuckoo_capacity)

        self._freq_filter: Optional[FrequencyFilter] = (
            FrequencyFilter(threshold=freq_threshold) if freq_threshold > 1 else None
        )
        self._bloom: Optional[BloomFilter] = (
            BloomFilter(expected_items=bloom_expected_items, false_positive_rate=bloom_fpr)
            if use_bloom_filter
            else None
        )

        # Set of keys that have been updated since the last parameter sync
        self._touched_keys: Set[int] = set()

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def lookup(self, feature_ids: List[int]) -> np.ndarray:
        """
        Return a (len(feature_ids), embedding_dim) matrix.

        Unknown IDs are returned as zero vectors; they are *not* admitted
        here — call ``observe`` first to drive admission.
        """
        result = np.zeros((len(feature_ids), self.embedding_dim), dtype=np.float32)
        for i, fid in enumerate(feature_ids):
            entry: Optional[EmbeddingEntry] = self._table.get(fid)
            if entry is not None:
                entry.touch()
                result[i] = entry.vector
        return result

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------

    def observe(self, feature_id: int) -> bool:
        """
        Record an observation of *feature_id* and admit it if eligible.

        Returns True if the ID is now present in the table.
        """
        # Already admitted
        if feature_id in self._table:
            return True

        # Frequency gate
        if self._freq_filter is not None:
            admitted_by_freq = self._freq_filter.observe(feature_id)
            if not admitted_by_freq:
                return False

        # Bloom gate (probabilistic — may have false positives)
        if self._bloom is not None:
            if feature_id not in self._bloom:
                self._bloom.add(feature_id)
                return False  # first time seen by bloom — wait for confirmation

        # Admit the ID
        vec = np.random.uniform(
            -self._init_scale, self._init_scale, self.embedding_dim
        ).astype(np.float32)
        self._table[feature_id] = EmbeddingEntry(vec)
        return True

    def observe_batch(self, feature_ids: List[int]) -> List[bool]:
        return [self.observe(fid) for fid in feature_ids]

    # ------------------------------------------------------------------
    # Gradient update (Adagrad)
    # ------------------------------------------------------------------

    def update(
        self,
        feature_ids: List[int],
        gradients: np.ndarray,
        learning_rate: float = 0.01,
    ) -> None:
        """
        Apply Adagrad gradient updates for *feature_ids*.

        Parameters
        ----------
        feature_ids : list of int
        gradients   : (len(feature_ids), embedding_dim) float32 array
        learning_rate : float
        """
        for i, fid in enumerate(feature_ids):
            entry: Optional[EmbeddingEntry] = self._table.get(fid)
            if entry is None:
                continue
            g = gradients[i]
            entry.grad_accum += g * g
            entry.vector -= learning_rate * g / (np.sqrt(entry.grad_accum) + 1e-8)
            entry.update_count += 1
            entry.touch()
            self._touched_keys.add(fid)

    # ------------------------------------------------------------------
    # TTL-based expiry
    # ------------------------------------------------------------------

    def evict_expired(self) -> int:
        """
        Remove all entries that have not been accessed within *ttl_seconds*.

        Returns the number of evicted entries.
        """
        if self.ttl_seconds is None:
            return 0
        cutoff = time.time() - self.ttl_seconds
        expired = [
            k for k, entry in self._table.items() if entry.last_access < cutoff
        ]
        for k in expired:
            del self._table[k]
            self._touched_keys.discard(k)
        return len(expired)

    # ------------------------------------------------------------------
    # Parameter sync support
    # ------------------------------------------------------------------

    def get_touched_embeddings(self) -> Dict[int, np.ndarray]:
        """
        Return embeddings for all keys updated since the last sync.
        Used by the parameter synchronisation mechanism.
        """
        result = {}
        for fid in self._touched_keys:
            entry: Optional[EmbeddingEntry] = self._table.get(fid)
            if entry is not None:
                result[fid] = entry.vector.copy()
        return result

    def clear_touched_keys(self) -> None:
        """Reset the touched-keys set after a successful sync."""
        self._touched_keys.clear()

    def apply_sync(self, updates: Dict[int, np.ndarray]) -> None:
        """
        Apply incoming embedding updates (from training PS) to this table
        (serving PS).  Unknown IDs are inserted as new entries.
        """
        for fid, vec in updates.items():
            entry: Optional[EmbeddingEntry] = self._table.get(fid)
            if entry is not None:
                entry.vector = vec.copy()
                entry.touch()
            else:
                new_entry = EmbeddingEntry(vec.copy())
                self._table[fid] = new_entry

    # ------------------------------------------------------------------
    # Snapshot / restore
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Serialise the table for checkpointing."""
        return {
            "embedding_dim": self.embedding_dim,
            "entries": {
                k: {
                    "vector": entry.vector.tolist(),
                    "last_access": entry.last_access,
                    "grad_accum": entry.grad_accum.tolist(),
                    "update_count": entry.update_count,
                }
                for k, entry in self._table.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore table from a previously saved state dict."""
        self._table = CuckooHashMap()
        for k_str, meta in state["entries"].items():
            k = int(k_str)
            entry = EmbeddingEntry(np.array(meta["vector"], dtype=np.float32))
            entry.last_access = meta["last_access"]
            entry.grad_accum = np.array(meta["grad_accum"], dtype=np.float32)
            entry.update_count = meta["update_count"]
            self._table[k] = entry

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._table)

    def stats(self) -> dict:
        return {
            "n_embeddings": len(self._table),
            "embedding_dim": self.embedding_dim,
            "touched_keys": len(self._touched_keys),
            "hash_table_stats": self._table.stats(),
            "ttl_seconds": self.ttl_seconds,
        }
