"""
Feature ID filtering heuristics (Section 2.1 of the paper).

Two complementary filters are applied *before* a feature ID is admitted
into the embedding table:

1. FrequencyFilter — count occurrences; admit only when count ≥ threshold.
2. BloomFilter     — probabilistic membership test to further reduce memory.
"""

from __future__ import annotations

import math
from typing import Optional

try:
    import mmh3  # MurmurHash3 — fast and high-quality

    def _murmurhash(key: int, seed: int) -> int:
        return mmh3.hash(str(key), seed, signed=False)

except ImportError:
    # Fallback: FNV-1a variant
    def _murmurhash(key: int, seed: int) -> int:  # type: ignore[misc]
        h = seed ^ 0x9747B28C
        h ^= key
        h ^= h >> 16
        h *= 0x45D9F3B
        h ^= h >> 16
        return h & 0xFFFFFFFF


class FrequencyFilter:
    """
    Counts occurrences of each feature ID and gates admission.

    An ID is *admitted* once its observed count reaches ``threshold``.
    IDs below the threshold are tracked in a lightweight counter dict;
    their counts are discarded once the threshold is met.

    Parameters
    ----------
    threshold : int
        Minimum number of occurrences required before an ID enters the
        embedding table.  Set to 1 to admit every ID immediately.
    """

    def __init__(self, threshold: int = 5) -> None:
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        self._threshold = threshold
        self._counts: dict[int, int] = {}

    @property
    def threshold(self) -> int:
        return self._threshold

    def observe(self, feature_id: int) -> bool:
        """
        Record one occurrence of *feature_id*.

        Returns
        -------
        bool
            True if the ID has just reached (or already exceeded) the
            admission threshold.
        """
        count = self._counts.get(feature_id, 0) + 1
        if count >= self._threshold:
            # Free the counter — no longer needed
            self._counts.pop(feature_id, None)
            return True
        self._counts[feature_id] = count
        return False

    def admit(self, feature_id: int) -> bool:
        """
        Returns True if *feature_id* has already been admitted (its
        counter was cleared after reaching the threshold).
        """
        return feature_id not in self._counts

    def reset(self) -> None:
        self._counts.clear()

    def __len__(self) -> int:
        """Number of IDs currently below the threshold (pending)."""
        return len(self._counts)


class BloomFilter:
    """
    A space-efficient probabilistic set that can test membership with a
    controlled false-positive rate.

    Used as an additional pre-filter on top of FrequencyFilter to save
    memory when the expected number of admitted IDs is large.

    Parameters
    ----------
    expected_items : int
        Anticipated number of distinct IDs that will be inserted.
    false_positive_rate : float
        Desired probability of a false positive (default 1 %).
    """

    def __init__(
        self,
        expected_items: int = 1_000_000,
        false_positive_rate: float = 0.01,
    ) -> None:
        self._n = expected_items
        self._p = false_positive_rate
        self._m, self._k = self._optimal_params(expected_items, false_positive_rate)
        self._bits = bytearray(math.ceil(self._m / 8))
        self._count = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def add(self, item: int) -> None:
        """Insert *item* into the filter."""
        for seed in range(self._k):
            bit_idx = _murmurhash(item, seed) % self._m
            byte_idx, bit_offset = divmod(bit_idx, 8)
            self._bits[byte_idx] |= 1 << bit_offset
        self._count += 1

    def __contains__(self, item: int) -> bool:
        """Return True if *item* is *probably* in the set."""
        for seed in range(self._k):
            bit_idx = _murmurhash(item, seed) % self._m
            byte_idx, bit_offset = divmod(bit_idx, 8)
            if not (self._bits[byte_idx] & (1 << bit_offset)):
                return False
        return True

    def reset(self) -> None:
        self._bits = bytearray(math.ceil(self._m / 8))
        self._count = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def bit_count(self) -> int:
        return self._m

    @property
    def hash_count(self) -> int:
        return self._k

    @property
    def inserted(self) -> int:
        return self._count

    def estimated_fpr(self) -> float:
        """Estimate current false-positive rate given items inserted so far."""
        return (1 - math.exp(-self._k * self._count / self._m)) ** self._k

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _optimal_params(n: int, p: float) -> tuple[int, int]:
        """Compute optimal bit-array size m and number of hash functions k."""
        m = math.ceil(-n * math.log(p) / (math.log(2) ** 2))
        k = max(1, round((m / n) * math.log(2)))
        return m, k
