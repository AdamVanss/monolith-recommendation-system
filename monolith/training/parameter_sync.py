"""
Parameter Synchronisation — Training PS → Serving PS (Section 2.2.3).

Key design choices from the paper:
  1. Only *touched* sparse embeddings are transferred (incremental sync).
  2. Dense parameters are synced less frequently than sparse ones.
  3. Sync happens at a minute-level cadence (simulated here with step counts).

This module models a simplified in-process version of the distributed PS
setup; in production these would be separate machines communicating over RPC.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..embedding.embedding_table import CollisionlessEmbeddingTable


class ParameterSynchronizer:
    """
    Manages incremental synchronisation of parameters from a *training*
    parameter server to a *serving* parameter server.

    Parameters
    ----------
    sparse_sync_every : int
        Sync sparse embeddings every this many training steps.
    dense_sync_every : int
        Sync dense model weights every this many training steps.
        Should be >> sparse_sync_every (paper: minute vs. day level).
    """

    def __init__(
        self,
        sparse_sync_every: int = 10,
        dense_sync_every: int = 1000,
    ) -> None:
        self.sparse_sync_every = sparse_sync_every
        self.dense_sync_every = dense_sync_every
        self._step = 0
        self._sparse_syncs = 0
        self._dense_syncs = 0
        self._last_sparse_sync_time: Optional[float] = None
        self._last_dense_sync_time: Optional[float] = None

    def step(
        self,
        training_emb: CollisionlessEmbeddingTable,
        serving_emb: CollisionlessEmbeddingTable,
        training_model: nn.Module,
        serving_model: nn.Module,
    ) -> Dict[str, bool]:
        """
        Advance one training step and perform any pending syncs.

        Returns a dict indicating which syncs were performed.
        """
        self._step += 1
        synced = {"sparse": False, "dense": False}

        if self._step % self.sparse_sync_every == 0:
            self._sync_sparse(training_emb, serving_emb)
            synced["sparse"] = True

        if self._step % self.dense_sync_every == 0:
            self._sync_dense(training_model, serving_model)
            synced["dense"] = True

        return synced

    # ------------------------------------------------------------------
    # Internal sync routines
    # ------------------------------------------------------------------

    def _sync_sparse(
        self,
        training_emb: CollisionlessEmbeddingTable,
        serving_emb: CollisionlessEmbeddingTable,
    ) -> int:
        """
        Push only the touched sparse embeddings from training to serving.

        Returns the number of embeddings transferred.
        """
        updates = training_emb.get_touched_embeddings()
        serving_emb.apply_sync(updates)
        training_emb.clear_touched_keys()
        self._sparse_syncs += 1
        self._last_sparse_sync_time = time.time()
        return len(updates)

    def _sync_dense(
        self,
        training_model: nn.Module,
        serving_model: nn.Module,
    ) -> None:
        """
        Copy all dense parameters from the training model to the serving model.
        A deep copy is used to avoid aliasing.
        """
        serving_model.load_state_dict(
            copy.deepcopy(training_model.state_dict())
        )
        self._dense_syncs += 1
        self._last_dense_sync_time = time.time()

    # ------------------------------------------------------------------
    # Force a full sync (used at startup / recovery)
    # ------------------------------------------------------------------

    def force_sync(
        self,
        training_emb: CollisionlessEmbeddingTable,
        serving_emb: CollisionlessEmbeddingTable,
        training_model: nn.Module,
        serving_model: nn.Module,
    ) -> None:
        """Immediately sync both sparse and dense parameters."""
        self._sync_sparse(training_emb, serving_emb)
        self._sync_dense(training_model, serving_model)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def step_count(self) -> int:
        return self._step

    def stats(self) -> dict:
        return {
            "steps": self._step,
            "sparse_syncs": self._sparse_syncs,
            "dense_syncs": self._dense_syncs,
            "last_sparse_sync": self._last_sparse_sync_time,
            "last_dense_sync": self._last_dense_sync_time,
        }
