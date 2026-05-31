"""
MovieLens Experiment — Collision vs Collisionless Embedding Table.

Replicates Section 3.1.1 of the paper:
  - Dataset  : MovieLens ml-25m
  - Model    : DeepFM (FM + MLP)
  - Metric   : Test AUC per epoch
  - Baseline : IDs hashed with MD5 → hash collision
  - Ours     : Collisionless embedding table (CuckooHashMap)

Usage
-----
    python experiments/movielens_experiment.py --data_path ./data/ml-25m --epochs 10

Expected result (Figure 7):
  Collisionless consistently achieves higher test AUC and converges faster.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monolith.embedding.embedding_table import CollisionlessEmbeddingTable
from monolith.models.deepfm import DeepFM
from monolith.training.batch_trainer import BatchTrainer
from monolith.utils.metrics import evaluate_model

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_movielens(data_path: str, collision_hash_bits: Optional[int] = None):
    """
    Load and preprocess MovieLens ml-25m.

    Parameters
    ----------
    collision_hash_bits : int or None
        If set, MD5-hash IDs and keep only *collision_hash_bits* bits to
        simulate hash collisions (matches Table 1 of the paper).
    """
    ratings = pd.read_csv(os.path.join(data_path, "ratings.csv"))

    # Binarize: ≥ 3.5 → positive (Section 3.1.1 of the paper)
    ratings["label"] = (ratings["rating"] >= 3.5).astype(int)

    user_ids = ratings["userId"].values
    movie_ids = ratings["movieId"].values

    if collision_hash_bits is not None:
        # Simulate hash-trick collision (Section 3.1.1)
        modulo = 2 ** collision_hash_bits
        user_ids = np.array([
            int(hashlib.md5(str(u).encode()).hexdigest(), 16) % modulo
            for u in user_ids
        ])
        movie_ids = np.array([
            int(hashlib.md5(str(m).encode()).hexdigest(), 16) % modulo
            for m in movie_ids
        ])
    else:
        # Remap to contiguous 0-based indices
        uid_map = {u: i for i, u in enumerate(sorted(set(user_ids)))}
        mid_map = {m: i for i, m in enumerate(sorted(set(movie_ids)))}
        user_ids = np.array([uid_map[u] for u in user_ids])
        movie_ids = np.array([mid_map[m] for m in movie_ids])

    labels = ratings["label"].values
    return user_ids, movie_ids, labels


def make_batches(
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 1024,
) -> List[Tuple]:
    n = len(labels)
    idx = np.arange(n)
    np.random.shuffle(idx)
    batches = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_idx = idx[start:end]
        feature_ids_batch = [
            user_ids[b_idx].tolist(),
            movie_ids[b_idx].tolist(),
        ]
        batches.append((feature_ids_batch, labels[b_idx].astype(np.float32), None))
    return batches


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    data_path: str,
    epochs: int = 10,
    embedding_dim: int = 32,
    batch_size: int = 1024,
    freq_threshold: int = 3,
    collision_hash_bits: Optional[int] = None,
    seed: int = 42,
) -> List[float]:
    """Run one DeepFM training run and return per-epoch test AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n{'='*60}")
    mode = "COLLISIONLESS" if collision_hash_bits is None else f"HASH w/ COLLISION ({2**collision_hash_bits} buckets)"
    print(f"Mode: {mode}")
    print(f"{'='*60}")

    user_ids, movie_ids, labels = load_movielens(data_path, collision_hash_bits)
    print(f"Dataset: {len(labels):,} ratings | {len(np.unique(user_ids)):,} users | {len(np.unique(movie_ids)):,} movies")

    # Warm-up: observe all IDs to pass frequency filter
    emb_table = CollisionlessEmbeddingTable(
        embedding_dim=embedding_dim,
        freq_threshold=freq_threshold,
        use_bloom_filter=False,   # disabled for cleaner experiment
        ttl_seconds=None,
    )
    print("Observing feature IDs through frequency filter...")
    for uid in np.unique(user_ids):
        for _ in range(freq_threshold):
            emb_table.observe(int(uid))
    for mid in np.unique(movie_ids):
        for _ in range(freq_threshold):
            emb_table.observe(int(mid))
    print(f"Admitted {len(emb_table):,} embeddings")

    # Train/test split (chronological — last 20 %)
    split = int(len(labels) * 0.8)
    train_users, test_users = user_ids[:split], user_ids[split:]
    train_movies, test_movies = movie_ids[:split], movie_ids[split:]
    train_labels, test_labels = labels[:split], labels[split:]

    train_batches = make_batches(train_users, train_movies, train_labels, batch_size)
    test_batches = make_batches(test_users, test_movies, test_labels, batch_size)

    model = DeepFM(
        embedding_dim=embedding_dim,
        n_fields=2,
        n_dense=0,
        mlp_dims=[256, 128, 64],
        dropout=0.1,
    )
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    trainer = BatchTrainer(
        model=model,
        embedding_table=emb_table,
        optimizer=optimizer,
        device="cpu",
        embed_lr=0.01,
    )

    auc_history = []
    for epoch in range(1, epochs + 1):
        np.random.shuffle(train_batches)
        metrics = trainer.train_epoch(iter(train_batches), len(train_batches), desc=f"Epoch {epoch}")
        test_metrics = evaluate_model(model, emb_table, test_batches)
        print(f"  Epoch {epoch:2d} | train_loss={metrics['loss']:.4f} | test_auc={test_metrics['auc']:.4f}")
        auc_history.append(test_metrics["auc"])

    return auc_history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MovieLens Collision vs Collisionless Experiment")
    parser.add_argument("--data_path", type=str, required=True, help="Path to ml-25m directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--freq_threshold", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Collisionless run
    collisionless_aucs = run_experiment(
        data_path=args.data_path,
        epochs=args.epochs,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        freq_threshold=args.freq_threshold,
        collision_hash_bits=None,
        seed=args.seed,
    )

    # Collision run — MD5 hash to ~17 bits to produce ~7.7% user collision rate
    collision_aucs = run_experiment(
        data_path=args.data_path,
        epochs=args.epochs,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        freq_threshold=args.freq_threshold,
        collision_hash_bits=17,
        seed=args.seed,
    )

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Epoch':>6} | {'Collisionless AUC':>18} | {'Hash w/ Collision AUC':>21}")
    print("-" * 60)
    for ep, (c0, c1) in enumerate(zip(collisionless_aucs, collision_aucs), 1):
        print(f"{ep:>6} | {c0:>18.4f} | {c1:>21.4f}")

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), collisionless_aucs, marker="o", label="collision-free hash")
        plt.plot(range(1, args.epochs + 1), collision_aucs, marker="s", label="hash w/ collision")
        plt.xlabel("epoch")
        plt.ylabel("test AUC")
        plt.title("Effect of Embedding Collision on DeepFM — MovieLens")
        plt.legend()
        plt.tight_layout()
        plt.savefig("movielens_collision_auc.png", dpi=150)
        print("\nSaved plot to movielens_collision_auc.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
