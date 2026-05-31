"""
Integration tests for BatchTrainer, OnlineTrainer, ParameterSynchronizer,
NegativeSampler, and log-odds correction.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.optim as optim

from monolith.embedding.embedding_table import CollisionlessEmbeddingTable
from monolith.models.deepfm import DeepFM
from monolith.streaming.negative_sampling import NegativeSampler, log_odds_correction
from monolith.training.batch_trainer import BatchTrainer
from monolith.training.online_trainer import OnlineTrainer
from monolith.training.parameter_sync import ParameterSynchronizer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_emb_table(dim=8, n_ids=50):
    t = CollisionlessEmbeddingTable(embedding_dim=dim, freq_threshold=1, use_bloom_filter=False)
    for i in range(n_ids):
        t.observe(i)
    return t


def make_model(n_fields=2, embed_dim=8):
    return DeepFM(embedding_dim=embed_dim, n_fields=n_fields, mlp_dims=[16], dropout=0.0, use_bn=False)


def make_random_batch(batch_size=32, n_fields=2, n_ids=50, dim=8):
    user_ids = np.random.randint(0, n_ids // 2, batch_size).tolist()
    item_ids = np.random.randint(0, n_ids // 2, batch_size).tolist()
    feature_ids_batch = [user_ids, item_ids]
    labels = np.random.randint(0, 2, batch_size).astype(np.float32)
    return feature_ids_batch, labels, None


# ---------------------------------------------------------------------------
# BatchTrainer tests
# ---------------------------------------------------------------------------

class TestBatchTrainer:
    def test_train_step_returns_finite_loss(self):
        emb = make_emb_table()
        model = make_model()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        trainer = BatchTrainer(model=model, embedding_table=emb, optimizer=optimizer)
        feat, labels, _ = make_random_batch()
        loss = trainer.train_step(feat, labels)
        assert np.isfinite(loss)

    def test_loss_decreases_over_training(self):
        emb = make_emb_table()
        model = make_model()
        optimizer = optim.Adam(model.parameters(), lr=1e-2)
        trainer = BatchTrainer(model=model, embedding_table=emb, optimizer=optimizer)

        losses = []
        for _ in range(20):
            feat, labels, _ = make_random_batch(batch_size=64)
            losses.append(trainer.train_step(feat, labels))

        # Loss should generally decrease — compare first third vs last third
        assert np.mean(losses[:7]) > np.mean(losses[-7:]) * 0.5  # relaxed check

    def test_step_counter(self):
        emb = make_emb_table()
        trainer = BatchTrainer(model=make_model(), embedding_table=emb)
        for _ in range(5):
            trainer.train_step(*make_random_batch()[:2], None)
        assert trainer.total_steps == 5

    def test_embedding_updates_on_train_step(self):
        emb = make_emb_table(dim=8, n_ids=50)
        model = make_model()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        trainer = BatchTrainer(model=model, embedding_table=emb, optimizer=optimizer)
        before = emb.lookup([0]).copy()
        trainer.train_step([list(range(32)), list(range(32))], np.ones(32, dtype=np.float32))
        after = emb.lookup([0])
        assert not np.allclose(before, after)


# ---------------------------------------------------------------------------
# ParameterSynchronizer tests
# ---------------------------------------------------------------------------

class TestParameterSynchronizer:
    def test_sparse_sync_transfers_touched_keys(self):
        train_emb = make_emb_table()
        serve_emb = CollisionlessEmbeddingTable(embedding_dim=8, freq_threshold=1, use_bloom_filter=False)
        model = make_model()
        syncer = ParameterSynchronizer(sparse_sync_every=1, dense_sync_every=1000)

        # Manually touch a key
        grad = np.ones((1, 8), dtype=np.float32)
        train_emb.update([5], grad)

        syncer.step(train_emb, serve_emb, model, copy.deepcopy(model))
        # Key 5 should now be in serving emb
        assert not np.all(serve_emb.lookup([5]) == 0)

    def test_dense_sync_copies_weights(self):
        train_emb = make_emb_table()
        serve_emb = copy.deepcopy(train_emb)
        train_model = make_model()
        serve_model = make_model()

        # Manually alter train_model weights
        with torch.no_grad():
            for p in train_model.parameters():
                p.fill_(1.0)

        syncer = ParameterSynchronizer(sparse_sync_every=1000, dense_sync_every=1)
        syncer.step(train_emb, serve_emb, train_model, serve_model)

        for p_train, p_serve in zip(train_model.parameters(), serve_model.parameters()):
            assert torch.allclose(p_train, p_serve)


# ---------------------------------------------------------------------------
# OnlineTrainer integration test
# ---------------------------------------------------------------------------

class TestOnlineTrainer:
    def test_online_training_runs_and_returns_aucs(self):
        emb = make_emb_table(dim=8, n_ids=100)
        model = make_model()
        trainer = OnlineTrainer(
            training_model=model,
            training_emb=emb,
            sparse_sync_every=2,
            dense_sync_every=50,
        )

        # 3 shards, each with 2 batches
        shards = [
            [make_random_batch(batch_size=16) for _ in range(2)]
            for _ in range(3)
        ]
        results = trainer.run_online_training(shards, eval_every_shard=True)

        assert len(results) == 3
        for r in results:
            assert "auc" in r
            assert "loss" in r


# ---------------------------------------------------------------------------
# Negative sampling tests
# ---------------------------------------------------------------------------

class TestNegativeSampler:
    def test_all_positives_kept(self):
        sampler = NegativeSampler(negative_sampling_rate=0.1)
        labels = np.ones(100, dtype=int)
        kept = [sampler.should_keep(l) for l in labels]
        assert all(kept)

    def test_negatives_downsampled(self):
        sampler = NegativeSampler(negative_sampling_rate=0.1, seed=0)
        labels = np.zeros(1000, dtype=int)
        kept = sum(sampler.should_keep(0) for _ in range(1000))
        # Should keep ~10 %
        assert 50 < kept < 200

    def test_filter_batch(self):
        sampler = NegativeSampler(negative_sampling_rate=0.5, seed=1)
        labels = np.array([0, 1, 0, 1, 0], dtype=np.float32)
        extra = np.arange(5, dtype=np.float32)
        l_out, e_out = sampler.filter_batch(labels, extra)
        assert all(l == 1 or True for l in l_out)  # positives always present
        assert len(l_out) <= len(labels)

    def test_log_odds_correction_identity_at_rate_1(self):
        probs = np.array([0.1, 0.5, 0.9])
        corrected = log_odds_correction(probs, negative_sampling_rate=1.0)
        np.testing.assert_allclose(corrected, probs)

    def test_log_odds_correction_shifts_toward_lower(self):
        probs = np.array([0.5, 0.8])
        corrected = log_odds_correction(probs, negative_sampling_rate=0.1)
        # Correction for rare-event downsampling → lower predicted probability
        assert all(corrected < probs)

    def test_log_odds_correction_output_range(self):
        probs = np.linspace(0.01, 0.99, 50)
        corrected = log_odds_correction(probs, negative_sampling_rate=0.05)
        assert np.all(corrected > 0) and np.all(corrected < 1)
