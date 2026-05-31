"""
Cuckoo HashMap — the collision-free hash table at the core of Monolith.

Design (Section 2.1 of the paper):
  - Two independent tables T0, T1 of equal capacity.
  - Two independent hash functions h0, h1.
  - A key x is stored in exactly one of {T0[h0(x)], T1[h1(x)]}.
  - Lookup:  O(1) worst-case (check two slots).
  - Delete:  O(1) worst-case.
  - Insert:  amortized O(1) expected; rehash on cycle.
"""

from __future__ import annotations

import random
from typing import Any, Iterator, Optional, Tuple

_EMPTY = object()  # sentinel for an empty slot


class CuckooHashMap:
    """
    A two-table cuckoo hash map mapping integer keys to arbitrary values.

    Parameters
    ----------
    capacity : int
        Initial capacity of *each* table (total slots = 2 * capacity).
    max_kicks : int
        Maximum displacement attempts before triggering a rehash.
    load_factor : float
        When n_items / (2 * capacity) exceeds this threshold, resize.
    seed : int
        Random seed for hash-function salts.
    """

    def __init__(
        self,
        capacity: int = 1024,
        max_kicks: int = 500,
        load_factor: float = 0.45,
        seed: int = 42,
    ) -> None:
        self._capacity = capacity
        self._max_kicks = max_kicks
        self._load_factor = load_factor
        self._rng = random.Random(seed)
        self._n_items = 0
        self._rehash_count = 0

        # Each table entry is (key, value) or _EMPTY
        self._T0: list = [_EMPTY] * capacity
        self._T1: list = [_EMPTY] * capacity

        # Hash salts are randomised on init and on every rehash
        self._salt0 = self._rng.randint(0, 2**32)
        self._salt1 = self._rng.randint(0, 2**32)

    # ------------------------------------------------------------------
    # Hash functions
    # ------------------------------------------------------------------

    def _h0(self, key: int) -> int:
        return ((key ^ self._salt0) * 2654435761) % self._capacity

    def _h1(self, key: int) -> int:
        return ((key ^ self._salt1) * 2246822519) % self._capacity

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._n_items

    def __contains__(self, key: int) -> bool:
        return self._find(key) is not None

    def __setitem__(self, key: int, value: Any) -> None:
        self.insert(key, value)

    def __getitem__(self, key: int) -> Any:
        result = self._find(key)
        if result is None:
            raise KeyError(key)
        return result

    def __delitem__(self, key: int) -> None:
        if not self.delete(key):
            raise KeyError(key)

    def get(self, key: int, default: Any = None) -> Any:
        result = self._find(key)
        return result if result is not None else default

    def items(self) -> Iterator[Tuple[int, Any]]:
        for slot in self._T0:
            if slot is not _EMPTY:
                yield slot
        for slot in self._T1:
            if slot is not _EMPTY:
                yield slot

    def keys(self) -> Iterator[int]:
        for k, _ in self.items():
            yield k

    def values(self) -> Iterator[Any]:
        for _, v in self.items():
            yield v

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _find(self, key: int) -> Optional[Any]:
        """Return the value for *key*, or None if absent."""
        slot0 = self._T0[self._h0(key)]
        if slot0 is not _EMPTY and slot0[0] == key:
            return slot0[1]
        slot1 = self._T1[self._h1(key)]
        if slot1 is not _EMPTY and slot1[0] == key:
            return slot1[1]
        return None

    def insert(self, key: int, value: Any) -> None:
        """Insert or update *key* → *value*."""
        # Update existing entry in place
        i0 = self._h0(key)
        if self._T0[i0] is not _EMPTY and self._T0[i0][0] == key:
            self._T0[i0] = (key, value)
            return
        i1 = self._h1(key)
        if self._T1[i1] is not _EMPTY and self._T1[i1][0] == key:
            self._T1[i1] = (key, value)
            return

        # Resize if needed before inserting
        if self._n_items >= self._load_factor * 2 * self._capacity:
            self._resize()

        self._n_items += 1
        self._cuckoo_insert(key, value)

    def _cuckoo_insert(self, key: int, value: Any) -> None:
        """Perform the cuckoo displacement loop for a *new* (key, value) pair."""
        current_key, current_val = key, value
        use_t0 = True  # alternate which table we try first

        for _ in range(self._max_kicks):
            if use_t0:
                idx = self._h0(current_key)
                evicted = self._T0[idx]
                self._T0[idx] = (current_key, current_val)
                if evicted is _EMPTY:
                    return
                current_key, current_val = evicted
                use_t0 = False
            else:
                idx = self._h1(current_key)
                evicted = self._T1[idx]
                self._T1[idx] = (current_key, current_val)
                if evicted is _EMPTY:
                    return
                current_key, current_val = evicted
                use_t0 = True

        # Cycle detected → rehash and retry
        self._rehash()
        self._cuckoo_insert(current_key, current_val)

    def delete(self, key: int) -> bool:
        """Remove *key*. Returns True if the key was present."""
        i0 = self._h0(key)
        if self._T0[i0] is not _EMPTY and self._T0[i0][0] == key:
            self._T0[i0] = _EMPTY
            self._n_items -= 1
            return True
        i1 = self._h1(key)
        if self._T1[i1] is not _EMPTY and self._T1[i1][0] == key:
            self._T1[i1] = _EMPTY
            self._n_items -= 1
            return True
        return False

    # ------------------------------------------------------------------
    # Resize / rehash helpers
    # ------------------------------------------------------------------

    def _resize(self) -> None:
        self._rehash(new_capacity=self._capacity * 2)

    def _rehash(self, new_capacity: Optional[int] = None) -> None:
        """Re-insert all items with fresh hash salts (and optionally a new capacity)."""
        self._rehash_count += 1
        old_items = list(self.items())

        self._capacity = new_capacity or self._capacity
        self._T0 = [_EMPTY] * self._capacity
        self._T1 = [_EMPTY] * self._capacity
        self._salt0 = self._rng.randint(0, 2**32)
        self._salt1 = self._rng.randint(0, 2**32)
        self._n_items = 0

        for k, v in old_items:
            self._n_items += 1
            self._cuckoo_insert(k, v)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def rehash_count(self) -> int:
        return self._rehash_count

    def load(self) -> float:
        return self._n_items / (2 * self._capacity)

    def stats(self) -> dict:
        return {
            "n_items": self._n_items,
            "capacity_per_table": self._capacity,
            "total_slots": 2 * self._capacity,
            "load_factor": self.load(),
            "rehash_count": self._rehash_count,
        }
