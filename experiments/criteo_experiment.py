"""
Criteo Experiment — Simulated Online Training (Algorithm 1).

Replicates Section 3.1.2 and 3.2.2 of the paper:
  - Dataset  : Criteo Display Ads Challenge (7 days of CTR data)
  - Model    : DeepFM
  - Metric   : Online serving AUC per shard
  - Variants : N = 10 (5hr), 50 (1hr), 100 (30min) shards

Usage
-----
    python experiments/criteo_experiment.py --data_path ./data/criteo --n_shards 100

The script expects a TSV file with columns:
  label, int_feat_0..12 (13 integer features), cat_feat_0..25 (26 categorical features)
as provided by the Kaggle Criteo competition.

Expected result (Figure 9 / Table 2):
  Online training consistently outperforms batch training, and smaller
  sync intervals produce higher AUC.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monolith.embedding.embedding_table import CollisionlessEmbeddingTable
from monolith.models.deepfm import DeepFM
from monolith.training.batch_trainer import BatchTrainer
from monolith.training.online_trainer import OnlineTrainer
from monolith.utils.metrics import compute_auc, evaluate_model

# ---------------------------------------------------------------------------
# Criteo data loading
# ---------------------------------------------------------------------------

CRITEO_INT_COLS = [f"I{i}" for i in range(1, 14)]
CRITEO_CAT_COLS = [f"C{i}" for i in range(1, 27)]
N_DENSE = len(CRITEO_INT_COLS)   # 13 integer features


def load_criteo(data_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load the Criteo TSV file."""
    cols = ["label"] + CRITEO_INT_COLS + CRITEO_CAT_COLS
    df = pd.read_csv(
        os.path.join(data_path, "train.txt"),
        sep="\t",
        names=cols,
        nrows=max_rows,
    )
    df.fillna({"label": 0}, inplace=True)
    for c in CRITEO_INT_COLS:
        df[c].fillna(0, inplace=True)
        # Log-transform for scale normalisation
        df[c] = np.log1p(df[c].clip(lower=0).astype(float))
    for c in CRITEO_CAT_COLS:
        df[c].fillna("MISSING", inplace=True)
        # Map categorical strings to integer IDs
        df[c] = pd.Categorical(df[c]).codes.astype(int)
    return df


def df_to_batches(
    df: pd.DataFrame,
    batch_size: int = 1024,
) -> List[Tuple]:
    """Convert a DataFrame slice to a list of model-ready batches."""
    n = len(df)
    labels = df["label"].values.astype(np.float32)
    dense = df[CRITEO_INT_COLS].values.astype(np.float32)
    # Each categorical column is a sparse feature field
    cat_arrays = [df[c].values.tolist() for c in CRITEO_CAT_COLS]

    batches = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        feature_ids_batch = [col[start:end] for col in cat_arrays]
        batches.append((
            feature_ids_batch,
            labels[start:end],
            dense[start:end],
        ))
    return batches


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def run_criteo_experiment(
    data_path: str,
    n_shards: int = 100,
    batch_training_days: int = 5,
    online_training_days: int = 2,
    embedding_dim: int = 16,
    batch_size: int = 1024,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("Loading Criteo dataset...")
    df = load_criteo(data_path, max_rows=max_rows)
    total_rows = len(df)
    print(f"Loaded {total_rows:,} rows")

    # Split into batch-training portion and online-training portion
    split_idx = int(total_rows * batch_training_days / (batch_training_days + online_training_days))
    df_batch = df.iloc[:split_idx]
    df_online = df.iloc[split_idx:]
    print(f"Batch portion: {len(df_batch):,} | Online portion: {len(df_online):,}")

    # Build embedding table — admit all categorical IDs
    print("Building embedding table...")
    n_cat_vals = [int(df[c].max()) + 2 for c in CRITEO_CAT_COLS]
    emb_table = CollisionlessEmbeddingTable(
        embedding_dim=embedding_dim,
        freq_threshold=1,
        use_bloom_filter=False,
        ttl_seconds=None,
    )
    for c_idx, c in enumerate(CRITEO_CAT_COLS):
        for fid in df[c].unique():
            emb_table.observe(int(fid))
    print(f"Admitted {len(emb_table):,} embeddings")

    # Build model
    model = DeepFM(
        embedding_dim=embedding_dim,
        n_fields=len(CRITEO_CAT_COLS),
        n_dense=N_DENSE,
        mlp_dims=[256, 128, 64],
        dropout=0.1,
    )

    # ── Batch training ──────────────────────────────────────────────────
    print("\n[1/2] Batch training phase...")
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    trainer = BatchTrainer(model=model, embedding_table=emb_table, optimizer=optimizer)
    batch_train_batches = df_to_batches(df_batch, batch_size)
    trainer.train_epoch(iter(batch_train_batches), len(batch_train_batches), desc="Batch train")

    # ── Online training ──────────────────────────────────────────────────
    print(f"\n[2/2] Online training phase ({n_shards} shards)...")
    # Shard the online data chronologically
    shard_size = len(df_online) // n_shards
    shards_df = [df_online.iloc[i * shard_size:(i + 1) * shard_size] for i in range(n_shards)]

    # Online trainer — training + serving model are initialised identically
    online_trainer = OnlineTrainer(
        training_model=model,
        training_emb=emb_table,
        sparse_sync_every=1,   # sync after every batch in simulation
        dense_sync_every=n_shards,
    )

    # Batch-training baseline: evaluate same batch-trained model on each shard
    batch_aucs = []
    for shard_df in shards_df:
        shard_batches = df_to_batches(shard_df, batch_size)
        metrics = evaluate_model(
            online_trainer.serving_model, online_trainer.serving_emb, shard_batches
        )
        batch_aucs.append(metrics["auc"])

    # Run online training
    online_results = online_trainer.run_online_training(
        shards=[df_to_batches(s, batch_size) for s in shards_df],
        eval_every_shard=True,
    )
    online_aucs = [r["auc"] for r in online_results]

    print("\n" + "=" * 55)
    print(f"{'Shard':>6} | {'Online AUC':>12} | {'Batch AUC':>10}")
    print("-" * 55)
    for i, (oa, ba) in enumerate(zip(online_aucs, batch_aucs)):
        print(f"{i:>6} | {oa:>12.4f} | {ba:>10.4f}")

    avg_online = np.nanmean(online_aucs)
    avg_batch = np.nanmean(batch_aucs)
    print(f"\nAverage Online AUC: {avg_online:.4f}")
    print(f"Average Batch  AUC: {avg_batch:.4f}")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(n_shards)
        ax.plot(x, online_aucs, label="w/ online training", linewidth=1.5)
        ax.plot(x, batch_aucs, label="w/o online training (batch)", linewidth=1.5)
        ax.set_xlabel("Shard")
        ax.set_ylabel("AUC")
        ax.set_title(f"Online Training vs Batch Training (N={n_shards} shards) — Criteo")
        ax.legend()
        plt.tight_layout()
        out_file = f"criteo_online_training_n{n_shards}.png"
        plt.savefig(out_file, dpi=150)
        print(f"\nSaved plot to {out_file}")
    except ImportError:
        pass

    return {"online_aucs": online_aucs, "batch_aucs": batch_aucs}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Criteo Simulated Online Training Experiment")
    parser.add_argument("--data_path", type=str, required=True, help="Path to Criteo dataset directory")
    parser.add_argument("--n_shards", type=int, default=100, help="Number of online training shards (10=5hr, 50=1hr, 100=30min equivalent)")
    parser.add_argument("--embedding_dim", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_rows", type=int, default=None, help="Limit rows for quick testing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_criteo_experiment(
        data_path=args.data_path,
        n_shards=args.n_shards,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
