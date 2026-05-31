"""
Standalone ablation: hash collision impact on embedding quality.

This experiment uses synthetic data so it can run without any dataset download.
It demonstrates the core thesis of Monolith:
  "Collisionless embedding tables consistently outperform tables with hash collisions."

Usage
-----
    python experiments/collision_experiment.py
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monolith.embedding.embedding_table import CollisionlessEmbeddingTable
from monolith.models.deepfm import DeepFM
from monolith.training.batch_trainer import BatchTrainer
from monolith.utils.metrics import compute_auc

# ---------------------------------------------------------------------------
# Synthetic dataset with known user/item affinity structure
# ---------------------------------------------------------------------------

def generate_data(
    n_users: int = 2000,
    n_items: int = 1000,
    n_samples: int = 80_000,
    seed: int = 42,
) -> tuple:
    """
    Generate synthetic (user_id, item_id, label) data with true affinity.
    Users 0..n_users//2 prefer items 0..n_items//2 (group A).
    Users n_users//2.. prefer items n_items//2.. (group B).
    Collisions corrupt this structure by aliasing IDs across groups.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    user_ids, item_ids, labels = [], [], []
    for _ in range(n_samples):
        user_id = rng.randint(0, n_users - 1)
        item_id = rng.randint(0, n_items - 1)

        # True affinity: same group → higher probability positive
        user_group = user_id < n_users // 2
        item_group = item_id < n_items // 2
        p_positive = 0.7 if user_group == item_group else 0.1
        label = 1 if rng.random() < p_positive else 0

        user_ids.append(user_id)
        item_ids.append(item_id)
        labels.append(label)

    return np.array(user_ids), np.array(item_ids), np.array(labels, dtype=np.float32)


def apply_collision_hash(ids: np.ndarray, bucket_bits: int) -> np.ndarray:
    """Simulate hash collision by truncating IDs to *bucket_bits* bits."""
    return ids % (2 ** bucket_bits)


def make_batches(user_ids, item_ids, labels, batch_size=512):
    n = len(labels)
    idx = np.random.permutation(n)
    batches = []
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        batches.append(([user_ids[b].tolist(), item_ids[b].tolist()], labels[b], None))
    return batches


# ---------------------------------------------------------------------------
# Run one training configuration
# ---------------------------------------------------------------------------

def run_config(
    user_ids,
    item_ids,
    train_labels,
    test_users,
    test_items,
    test_labels,
    label: str,
    embedding_dim: int = 32,
    epochs: int = 10,
    seed: int = 42,
) -> list:
    torch.manual_seed(seed)
    np.random.seed(seed)

    emb_table = CollisionlessEmbeddingTable(
        embedding_dim=embedding_dim,
        freq_threshold=1,
        use_bloom_filter=False,
        ttl_seconds=None,
    )
    for uid in np.unique(user_ids):
        emb_table.observe(int(uid))
    for mid in np.unique(item_ids):
        emb_table.observe(int(mid))

    model = DeepFM(embedding_dim=embedding_dim, n_fields=2, mlp_dims=[128, 64])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    trainer = BatchTrainer(model=model, embedding_table=emb_table, optimizer=optimizer)

    test_batches = make_batches(test_users, test_items, test_labels)
    auc_history = []

    for epoch in range(1, epochs + 1):
        train_batches = make_batches(user_ids, item_ids, train_labels)
        trainer.train_epoch(iter(train_batches), len(train_batches), desc=f"[{label}] Epoch {epoch}")

        all_preds, all_labels = [], []
        model.eval()
        with torch.no_grad():
            for feat_ids, lbls, _ in test_batches:
                n = len(lbls)
                emb = np.zeros((n, 2, embedding_dim), dtype=np.float32)
                for fi, fids in enumerate(feat_ids):
                    emb[:, fi, :] = emb_table.lookup(fids)
                emb_t = torch.tensor(emb)
                probs = model.predict_proba(emb_t).numpy()
                all_preds.extend(probs.tolist())
                all_labels.extend(lbls.tolist())
        auc = compute_auc(np.array(all_labels), np.array(all_preds))
        print(f"  [{label}] Epoch {epoch} | test AUC = {auc:.4f}")
        auc_history.append(auc)

    return auc_history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    N_USERS, N_ITEMS = 2000, 1000
    EPOCHS = 10
    BUCKET_BITS = 9   # 2^9 = 512 buckets → ~collision rate matching Table 1

    print("Generating synthetic dataset with affinity structure...")
    user_ids, item_ids, labels = generate_data(N_USERS, N_ITEMS)

    split = int(len(labels) * 0.8)
    train_u, test_u = user_ids[:split], user_ids[split:]
    train_m, test_m = item_ids[:split], item_ids[split:]
    train_l, test_l = labels[:split], labels[split:]

    # ── Collisionless ────────────────────────────────────────────────────
    print("\n[1/2] Collisionless embedding table")
    cl_aucs = run_config(train_u, train_m, train_l, test_u, test_m, test_l,
                         label="collisionless", epochs=EPOCHS)

    # ── With collision ────────────────────────────────────────────────────
    print(f"\n[2/2] Hash-with-collision (bucket_bits={BUCKET_BITS})")
    coll_train_u = apply_collision_hash(train_u, BUCKET_BITS)
    coll_test_u  = apply_collision_hash(test_u,  BUCKET_BITS)
    coll_train_m = apply_collision_hash(train_m, BUCKET_BITS)
    coll_test_m  = apply_collision_hash(test_m,  BUCKET_BITS)

    coll_aucs = run_config(coll_train_u, coll_train_m, train_l,
                           coll_test_u, coll_test_m, test_l,
                           label="hash-collision", epochs=EPOCHS)

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"{'Epoch':>5} | {'Collisionless':>14} | {'Hash Collision':>14}")
    print("-" * 50)
    for ep, (c0, c1) in enumerate(zip(cl_aucs, coll_aucs), 1):
        marker = " ✓" if c0 > c1 else ""
        print(f"{ep:>5} | {c0:>14.4f} | {c1:>14.4f}{marker}")

    wins = sum(c0 > c1 for c0, c1 in zip(cl_aucs, coll_aucs))
    print(f"\nCollisionless wins {wins}/{EPOCHS} epochs")

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, EPOCHS + 1), cl_aucs, marker="o", label="collision-free hash")
        plt.plot(range(1, EPOCHS + 1), coll_aucs, marker="s", label="hash w/ collision")
        plt.xlabel("Epoch")
        plt.ylabel("Test AUC")
        plt.title("Effect of Embedding Collision — Synthetic Data")
        plt.legend()
        plt.tight_layout()
        plt.savefig("synthetic_collision_auc.png", dpi=150)
        print("Saved plot to synthetic_collision_auc.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
