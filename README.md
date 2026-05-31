# Monolith: Real-Time Recommendation System with Collisionless Embedding Table

A from-scratch Python implementation of the **Monolith** system described in the paper:

> *Monolith: Real Time Recommendation System With Collisionless Embedding Table*  
> Zhuoran Liu et al., ByteDance Inc. — ORSUM@ACM RecSys 2022  
> [arXiv:2209.07663](https://arxiv.org/abs/2209.07663)

---

## Overview

Monolith addresses two fundamental challenges in industrial recommendation systems:

1. **Sparsity & Dynamism** — User and item IDs form an enormous, ever-growing sparse feature space. Traditional fixed-size embedding tables with hash-trick collisions degrade model quality.
2. **Concept Drift** — User interests change rapidly. Batch training is too slow to capture real-time feedback.

### Key Contributions Implemented

| Component | Description |
|-----------|-------------|
| **Cuckoo HashMap** | Collision-free hash table with O(1) lookup/delete, amortized O(1) insert |
| **Collisionless Embedding Table** | Wraps Cuckoo HashMap with frequency filtering, probabilistic (Bloom) filter, and TTL-based expiry |
| **DeepFM Model** | Factorization Machine + Deep MLP for CTR prediction |
| **Batch Trainer** | Standard mini-batch training over historical data |
| **Online Trainer** | Real-time streaming training with incremental parameter sync |
| **Parameter Sync** | Touched-key-set based sparse sync from training PS → serving PS |
| **Online Joiner** | Joins feature streams with user action logs; in-memory + on-disk fallback |
| **Negative Sampling** | Downsamples negatives with log-odds correction for unbiased estimation |
| **Fault Tolerance** | Periodic snapshot & restore of model state |

---

## Architecture

```
[User Actions] ──► [Log Kafka]
                        │
[Feature Kafka] ──► [Online Joiner (Flink-like)]
                        │
              [Training Example Queue]
               ┌────────┴──────────┐
        [Batch Training]    [Online Training]
         (from HDFS)         (streaming)
               │                   │
        [Training PS] ◄────────────┘
               │  (incremental sparse sync)
        [Serving PS]
               │
          [Model Server] ◄── [User Request]
```

---

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.9+
- PyTorch 2.x
- scikit-learn
- numpy
- pandas
- tqdm

---

## Project Structure

```
monolith/
├── embedding/
│   ├── cuckoo_hash.py        # Cuckoo HashMap core
│   ├── embedding_table.py    # Collisionless embedding table
│   └── filters.py            # Frequency filter + Bloom filter
├── models/
│   ├── base_model.py         # Abstract base model
│   └── deepfm.py             # DeepFM (FM + MLP)
├── training/
│   ├── batch_trainer.py      # Batch training loop
│   ├── online_trainer.py     # Online training + param sync
│   └── parameter_sync.py     # PS ↔ Serving PS synchronization
├── streaming/
│   ├── joiner.py             # Online feature joiner
│   ├── negative_sampling.py  # Negative sampling + log-odds correction
│   └── data_stream.py        # Mock streaming data generator
└── utils/
    ├── metrics.py            # AUC and evaluation utilities
    └── checkpoint.py         # Snapshot / fault-tolerance

experiments/
├── movielens_experiment.py   # Collision vs collisionless on MovieLens
├── criteo_experiment.py      # Simulated online training on Criteo
└── collision_experiment.py   # Ablation: hash collision impact

tests/
├── test_cuckoo_hash.py
├── test_embedding_table.py
├── test_deepfm.py
└── test_online_training.py

notebooks/
└── demo.ipynb
```

---

## Running Experiments

### 1. MovieLens: Collision vs Collisionless
```bash
# Download MovieLens ml-25m from https://grouplens.org/datasets/movielens/25m/
python experiments/movielens_experiment.py --data_path ./data/ml-25m --epochs 10
```

### 2. Criteo: Simulated Online Training
```bash
# Download Criteo Display Ads Challenge dataset
python experiments/criteo_experiment.py --data_path ./data/criteo --n_shards 100
```

### 3. Unit Tests
```bash
python -m pytest tests/ -v
```

---

## Core Algorithms

### Cuckoo Hashing
Two tables T₀, T₁ with independent hash functions h₀, h₁. On insert of key *x*:
1. Try slot h₀(x) in T₀
2. If occupied by *y*, evict *y* and try h₁(y) in T₁
3. Repeat until all keys settle or max-iterations reached → rehash

### Simulated Online Training (Algorithm 1 from paper)
```
θ_train ← Train(D_batch, θ_train)          # Batch training
for i = 1 … N:
    θ_serve ← θ_train                       # Sync to serving model
    AUC_i  = Evaluate(θ_serve, D_online_i)  # Evaluate on new shard
    θ_train ← Train(D_online_i, θ_train)    # Update with new data
```

### Log-Odds Correction for Negative Sampling
When negative examples are downsampled by rate *r*:
```
p_corrected = p_raw / (p_raw + (1 - p_raw) / r)
```

---

## Citation

```bibtex
@inproceedings{liu2022monolith,
  title     = {Monolith: Real Time Recommendation System With Collisionless Embedding Table},
  author    = {Liu, Zhuoran and Zou, Leqi and Zou, Xuan and Wang, Caihua and
               Zhang, Biao and Tang, Da and Zhu, Bolin and Zhu, Yijie and
               Wu, Peng and Wang, Ke and Cheng, Youlong},
  booktitle = {ORSUM@ACM RecSys 2022},
  year      = {2022}
}
```
