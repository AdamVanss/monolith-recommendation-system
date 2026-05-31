"""Unit tests for CollisionlessEmbeddingTable and filters."""

import time

import numpy as np
import pytest

from monolith.embedding.embedding_table import CollisionlessEmbeddingTable
from monolith.embedding.filters import BloomFilter, FrequencyFilter


class TestFrequencyFilter:
    def test_admit_after_threshold(self):
        f = FrequencyFilter(threshold=3)
        assert not f.observe(1)
        assert not f.observe(1)
        assert f.observe(1)

    def test_threshold_one_admits_immediately(self):
        f = FrequencyFilter(threshold=1)
        assert f.observe(42)

    def test_multiple_ids_independent(self):
        f = FrequencyFilter(threshold=3)
        f.observe(1)
        assert not f.observe(2)  # id 2 first observation — below threshold
        f.observe(1)
        assert f.observe(1)      # id 1 reaches threshold=3
        assert not f.observe(2)  # id 2 only has 1 observation — still pending

    def test_counter_cleared_after_admission(self):
        f = FrequencyFilter(threshold=2)
        f.observe(10)
        f.observe(10)
        assert len(f) == 0  # counter freed after threshold


class TestBloomFilter:
    def test_contains_after_add(self):
        bf = BloomFilter(expected_items=1000, false_positive_rate=0.01)
        bf.add(123)
        assert 123 in bf

    def test_not_contains_before_add(self):
        bf = BloomFilter(expected_items=1000, false_positive_rate=0.01)
        # Probabilistically should not be present (could theoretically be FP)
        false_positives = sum(i in bf for i in range(1, 500))
        fpr = false_positives / 499
        assert fpr < 0.05  # well below 1 % target in this small test

    def test_reset(self):
        bf = BloomFilter(expected_items=100)
        bf.add(1)
        bf.reset()
        assert 1 not in bf

    def test_optimal_params_reasonable(self):
        bf = BloomFilter(expected_items=1_000_000, false_positive_rate=0.01)
        assert bf.hash_count > 0
        assert bf.bit_count > 0


class TestCollisionlessEmbeddingTable:
    def _make_table(self, freq=1, bloom=False, ttl=None, dim=8):
        return CollisionlessEmbeddingTable(
            embedding_dim=dim,
            freq_threshold=freq,
            use_bloom_filter=bloom,
            ttl_seconds=ttl,
        )

    def test_observe_and_lookup(self):
        t = self._make_table(freq=1)
        assert t.observe(1)
        emb = t.lookup([1])
        assert emb.shape == (1, 8)
        assert not np.all(emb == 0)

    def test_unknown_id_returns_zeros(self):
        t = self._make_table(freq=1)
        emb = t.lookup([9999])
        assert np.all(emb == 0)

    def test_frequency_filter_gate(self):
        t = self._make_table(freq=3)
        assert not t.observe(5)
        assert not t.observe(5)
        assert t.observe(5)
        emb = t.lookup([5])
        assert not np.all(emb == 0)

    def test_gradient_update_changes_embedding(self):
        t = self._make_table(freq=1, dim=4)
        t.observe(1)
        before = t.lookup([1]).copy()
        grad = np.ones((1, 4), dtype=np.float32) * 0.1
        t.update([1], grad, learning_rate=0.1)
        after = t.lookup([1])
        assert not np.allclose(before, after)

    def test_touched_keys_tracking(self):
        t = self._make_table(freq=1, dim=4)
        t.observe(10)
        t.observe(20)
        grad = np.ones((2, 4), dtype=np.float32)
        t.update([10, 20], grad)
        touched = t.get_touched_embeddings()
        assert 10 in touched
        assert 20 in touched
        t.clear_touched_keys()
        assert len(t.get_touched_embeddings()) == 0

    def test_apply_sync(self):
        t = self._make_table(freq=1, dim=4)
        vec = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        t.apply_sync({99: vec})
        result = t.lookup([99])
        np.testing.assert_allclose(result[0], vec)

    def test_ttl_eviction(self):
        t = CollisionlessEmbeddingTable(
            embedding_dim=4,
            freq_threshold=1,
            use_bloom_filter=False,
            ttl_seconds=0.01,  # 10 ms
        )
        t.observe(42)
        time.sleep(0.05)
        n_evicted = t.evict_expired()
        assert n_evicted == 1
        assert len(t) == 0

    def test_state_dict_roundtrip(self):
        t = self._make_table(freq=1, dim=4)
        t.observe(1)
        t.observe(2)
        state = t.state_dict()
        t2 = self._make_table(freq=1, dim=4)
        t2.load_state_dict(state)
        assert len(t2) == 2
        np.testing.assert_allclose(t2.lookup([1]), t.lookup([1]))

    def test_len(self):
        t = self._make_table(freq=1)
        for i in range(5):
            t.observe(i)
        assert len(t) == 5
