"""
Batch Training Stage (Section 2.2 of the paper).

Runs a standard mini-batch training loop over a fixed dataset.
One pass (epoch=1) is the paper's stated default for recommendation data,
though multiple epochs are supported for experimentation.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from ..embedding.embedding_table import CollisionlessEmbeddingTable
from ..models.base_model import BaseRecommendationModel


class BatchTrainer:
    """
    Batch trainer for Monolith.

    Parameters
    ----------
    model : BaseRecommendationModel
        The dense neural network (e.g. DeepFM).
    embedding_table : CollisionlessEmbeddingTable
        The sparse embedding table (updated via Adagrad).
    optimizer : torch.optim.Optimizer
        Optimizer for the dense model parameters.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(
        self,
        model: BaseRecommendationModel,
        embedding_table: CollisionlessEmbeddingTable,
        optimizer: Optional[optim.Optimizer] = None,
        device: str = "cpu",
        embed_lr: float = 0.01,
    ) -> None:
        self.model = model.to(device)
        self.embedding_table = embedding_table
        self.device = device
        self.embed_lr = embed_lr
        self.optimizer = optimizer or optim.Adam(model.parameters(), lr=1e-3)
        self._total_steps = 0

    # ------------------------------------------------------------------
    # Core training step
    # ------------------------------------------------------------------

    def train_step(
        self,
        feature_ids_batch: List[List[int]],
        labels: np.ndarray,
        dense_features: Optional[np.ndarray] = None,
    ) -> float:
        """
        One mini-batch training step.

        Parameters
        ----------
        feature_ids_batch : list of lists
            Each inner list contains feature IDs for one field across the
            batch.  Shape semantics: [n_fields][batch_size].
        labels : (batch_size,) float32 array, values in {0, 1}
        dense_features : (batch_size, n_dense) float32 array or None

        Returns
        -------
        float : binary cross-entropy loss value
        """
        batch_size = len(labels)
        n_fields = len(feature_ids_batch)

        # ---------- embedding lookup ----------
        emb_np = np.zeros(
            (batch_size, n_fields, self.embedding_table.embedding_dim), dtype=np.float32
        )
        for f_idx, field_ids in enumerate(feature_ids_batch):
            emb_np[:, f_idx, :] = self.embedding_table.lookup(field_ids)

        emb = torch.tensor(emb_np, device=self.device, requires_grad=True)
        label_t = torch.tensor(labels, dtype=torch.float32, device=self.device)

        dense_t = None
        if dense_features is not None:
            dense_t = torch.tensor(dense_features, dtype=torch.float32, device=self.device)

        # ---------- forward + loss ----------
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.model.compute_loss(emb, label_t, dense_t)
        loss.backward()
        self.optimizer.step()

        # ---------- propagate gradients to embedding table ----------
        if emb.grad is not None:
            emb_grad = emb.grad.detach().cpu().numpy()  # (B, F, D)
            for f_idx, field_ids in enumerate(feature_ids_batch):
                self.embedding_table.update(
                    field_ids, emb_grad[:, f_idx, :], learning_rate=self.embed_lr
                )

        self._total_steps += 1
        return loss.item()

    # ------------------------------------------------------------------
    # Full epoch loop
    # ------------------------------------------------------------------

    def train_epoch(
        self,
        data_iter: Iterator[Tuple[List[List[int]], np.ndarray, Optional[np.ndarray]]],
        n_batches: Optional[int] = None,
        desc: str = "Batch training",
    ) -> Dict[str, float]:
        """
        Run one full epoch over a data iterator.

        Parameters
        ----------
        data_iter : iterator yielding (feature_ids_batch, labels, dense_features)
        n_batches : optional int for tqdm progress bar
        desc : progress bar description

        Returns
        -------
        dict with 'loss' key
        """
        losses = []
        pbar = tqdm(data_iter, total=n_batches, desc=desc)
        for batch in pbar:
            feature_ids_batch, labels, dense_features = batch
            loss = self.train_step(feature_ids_batch, labels, dense_features)
            losses.append(loss)
            pbar.set_postfix({"loss": f"{loss:.4f}"})

        return {"loss": float(np.mean(losses))}

    @property
    def total_steps(self) -> int:
        return self._total_steps
