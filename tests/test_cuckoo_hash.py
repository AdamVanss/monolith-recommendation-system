"""Unit tests for CuckooHashMap."""

import pytest
from monolith.embedding.cuckoo_hash import CuckooHashMap


class TestCuckooHashMap:
    def test_insert_and_lookup(self):
        m = CuckooHashMap(capacity=64)
        m[1] = "a"
        m[2] = "b"
        assert m[1] == "a"
        assert m[2] == "b"

    def test_update_existing_key(self):
        m = CuckooHashMap(capacity=64)
        m[5] = "old"
        m[5] = "new"
        assert m[5] == "new"
        assert len(m) == 1

    def test_delete(self):
        m = CuckooHashMap(capacity=64)
        m[10] = "x"
        del m[10]
        assert 10 not in m
        assert len(m) == 0

    def test_delete_missing_raises(self):
        m = CuckooHashMap(capacity=64)
        with pytest.raises(KeyError):
            del m[999]

    def test_contains(self):
        m = CuckooHashMap(capacity=64)
        m[7] = "v"
        assert 7 in m
        assert 8 not in m

    def test_get_default(self):
        m = CuckooHashMap(capacity=64)
        assert m.get(42) is None
        assert m.get(42, "default") == "default"

    def test_len(self):
        m = CuckooHashMap(capacity=64)
        for i in range(10):
            m[i] = i
        assert len(m) == 10

    def test_no_collision(self):
        """All inserted keys must be independently retrievable."""
        m = CuckooHashMap(capacity=512)
        n = 300
        for i in range(n):
            m[i] = i * 10
        for i in range(n):
            assert m[i] == i * 10, f"Key {i} returned wrong value"

    def test_resize_on_high_load(self):
        """Inserting many items beyond load factor triggers resize."""
        m = CuckooHashMap(capacity=16, load_factor=0.4)
        for i in range(50):
            m[i] = i
        for i in range(50):
            assert m[i] == i

    def test_items_iterator(self):
        m = CuckooHashMap(capacity=64)
        data = {1: "a", 2: "b", 3: "c"}
        for k, v in data.items():
            m[k] = v
        result = dict(m.items())
        assert result == data

    def test_large_insertion(self):
        m = CuckooHashMap(capacity=128)
        n = 500
        for i in range(n):
            m[i * 7 + 3] = i
        assert len(m) == n
        for i in range(n):
            assert m[i * 7 + 3] == i

    def test_stats(self):
        m = CuckooHashMap(capacity=64)
        m[1] = 1
        stats = m.stats()
        assert stats["n_items"] == 1
        assert stats["capacity_per_table"] >= 64

    def test_load_factor_below_threshold(self):
        m = CuckooHashMap(capacity=1024, load_factor=0.45)
        for i in range(100):
            m[i] = i
        assert m.load() < 0.45
