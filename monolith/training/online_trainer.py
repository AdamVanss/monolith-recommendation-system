"""
Online Training Stage with Parameter Synchronisation (Section 2.2 of the paper).

Implements Algorithm 1 (Simulated Online Training):

    θ_train ← Train(D_batch, θ_train)
    for i = 1 … N:
        θ_serve ← θ_train                       # sparse sync
        AUC_i  = Evaluate(θ_serve, D_online_i)
        θ_train ← Train(D_online_i, θ_train)

The trainer maintains two separate model instances:
  - training_model / training_emb  — updated continuously from the stream
  - serving_model  / serving_emb   — only updated via periodic parameter sync
"""

from __future__ import annotations

import copy
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from ..embedding.embedding_table import CollisionlessEmbeddingTable
from ..models.base_model import BaseRecommendationModel
from ..utils.metrics import compute_auc
from .batch_trainer import BatchTrainer
from .parameter_sync import ParameterSynchronizer


class OnlineTrainer:
    """
    Online trainer that simulates the Training PS ↔ Serving PS dynamic.

    Parameters
    ----------
    training_model : BaseRecommendationModel
    training_emb   : CollisionlessEmbeddingTable
    serving_model  : BaseRecommendationModel  (deep-copied from training_model at init)
    serving_emb    : CollisionlessEmbeddingTable  (separate instance, shares no state)
    optimizer      : dense parameter optimizer for the training model
    sparse_sync_every : int  — sync sparse params every N steps
    dense_sync_every  : int  — sync dense params every N steps
    device : str
    embed_lr : float — learning rate for Adagrad embedding updates
    """

    def __init__(
        self,
        training_model: BaseRecommendationModel,
        training_emb: CollisionlessEmbeddingTable,
        serving_model: Optional[BaseRecommendationModel] = None,
        serving_emb: Optional[CollisionlessEmbeddingTable] = None,
        optimizer: Optional[optim.Optimizer] = None,
        sparse_sync_every: int = 10,
        dense_sync_every: int = 1000,
        device: str = "cpu",
        embed_lr: float = 0.01,
    ) -> None:
        self.device = device
        self.training_emb = training_emb
        self.embed_lr = embed_lr

        # Serving replicas — initialised as deep copies of training counterparts
        if serving_model is None:
            serving_model = copy.deepcopy(training_model)
        if serving_emb is None:
            serving_emb = copy.deepcopy(training_emb)

        self.serving_model = serving_model.to(device)
        self.serving_emb = serving_emb

        self._trainer = BatchTrainer(
            model=training_model,
            embedding_table=training_emb,
            optimizer=optimizer,
            device=device,
            embed_lr=embed_lr,
        )
        self.training_model = self._trainer.model

        self._syncer = ParameterSynchronizer(
            sparse_sync_every=sparse_sync_every,
            dense_sync_every=dense_sync_every,
        )

        self._shard_metrics: List[Dict] = []

    # ------------------------------------------------------------------
    # Simulated online training (Algorithm 1)
    # ------------------------------------------------------------------

    def run_online_training(
        self,
        shards: List[List[Tuple[List[List[int]], np.ndarray, Optional[np.ndarray]]]],
        eval_every_shard: bool = True,
    ) -> List[Dict]:
        """
        Execute Algorithm 1 over a list of data shards.

        Parameters
        ----------
        shards : list of shards, each shard is a list of batches
                 batch = (feature_ids_batch, labels, dense_features)
        eval_every_shard : bool
            If True, evaluate serving model on the *next* shard before training.

        Returns
        -------
        list of per-shard metric dicts
        """
        results = []
        n_shards = len(shards)

        for i, shard in enumerate(tqdm(shards, desc="Online training shards")):
            # ── Sync θ_train → θ_serve before evaluating on this shard ─────
            self._syncer.force_sync(
                self.training_emb,
                self.serving_emb,
                self.training_model,
                self.serving_model,
            )

            # ── Evaluate serving model on current shard ───────────────────
            auc = self._evaluate_shard(shard) if eval_every_shard else float("nan")

            # ── Train on current shard ────────────────────────────────────
            shard_loss = self._train_shard(shard, shard_idx=i)

            metrics = {
                "shard": i,
                "auc": auc,
                "loss": shard_loss,
                "sync_stats": self._syncer.stats(),
            }
            results.append(metrics)
            self._shard_metrics.append(metrics)

        return results

    # ------------------------------------------------------------------
    # Step-level training (used inside run_online_training and externally)
    # ------------------------------------------------------------------

    def train_step(
        self,
        feature_ids_batch: List[List[int]],
        labels: np.ndarray,
        dense_features: Optional[np.ndarray] = None,
    ) -> float:
        """Single training step + conditional parameter sync."""
        loss = self._trainer.train_step(feature_ids_batch, labels, dense_features)
        self._syncer.step(
            self.training_emb,
            self.serving_emb,
            self.training_model,
            self.serving_model,
        )
        return loss

    # ------------------------------------------------------------------
    # Evaluation (serving model)
    # ------------------------------------------------------------------

    def evaluate(
        self,
        feature_ids_batch: List[List[int]],
        labels: np.ndarray,
        dense_features: Optional[np.ndarray] = None,
        use_serving: bool = True,
    ) -> float:
        """Return AUC for a batch using the serving model."""
        model = self.serving_model if use_serving else self.training_model
        emb_table = self.serving_emb if use_serving else self.training_emb

        batch_size = len(labels)
        n_fields = len(feature_ids_batch)
        emb_np = np.zeros(
            (batch_size, n_fields, emb_table.embedding_dim), dtype=np.float32
        )
        for f_idx, field_ids in enumerate(feature_ids_batch):
            emb_np[:, f_idx, :] = emb_table.lookup(field_ids)

        emb_t = torch.tensor(emb_np, device=self.device)
        dense_t = (
            torch.tensor(dense_features, dtype=torch.float32, device=self.device)
            if dense_features is not None
            else None
        )
        probs = model.predict_proba(emb_t, dense_t).cpu().numpy()
        return compute_auc(labels, probs)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _train_shard(self, shard, shard_idx: int = 0) -> float:
        losses = []
        for feature_ids_batch, labels, dense_features in shard:
            loss = self.train_step(feature_ids_batch, labels, dense_features)
            losses.append(loss)
        return float(np.mean(losses)) if losses else float("nan")

    def _evaluate_shard(self, shard) -> float:
        all_labels, all_probs = [], []
        model = self.serving_model
        model.eval()

        for feature_ids_batch, labels, dense_features in shard:
            batch_size = len(labels)
            n_fields = len(feature_ids_batch)
            emb_np = np.zeros(
                (batch_size, n_fields, self.serving_emb.embedding_dim), dtype=np.float32
            )
            for f_idx, field_ids in enumerate(feature_ids_batch):
                emb_np[:, f_idx, :] = self.serving_emb.lookup(field_ids)

            emb_t = torch.tensor(emb_np, device=self.device)
            dense_t = (
                torch.tensor(dense_features, dtype=torch.float32, device=self.device)
                if dense_features is not None
                else None
            )
            with torch.no_grad():
                probs = model.predict_proba(emb_t, dense_t).cpu().numpy()
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.tolist())

        if len(set(all_labels)) < 2:
            return float("nan")
        return compute_auc(np.array(all_labels), np.array(all_probs))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def shard_metrics(self) -> List[Dict]:
        return self._shard_metrics

    def sync_stats(self) -> dict:
        return self._syncer.stats()
