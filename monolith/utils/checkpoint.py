"""
Fault Tolerance via Periodic Snapshots (Section 2.3 of the paper).

Design choices from the paper:
  - Daily snapshots of training PS are sufficient due to PS failure rates.
  - Sparse parameters (embeddings) + dense model weights are both checkpointed.
  - In case of PS failure: restore from latest snapshot and resume online training.

This module provides a lightweight file-based checkpoint mechanism using
PyTorch's torch.save / torch.load for dense parameters and JSON for the
embedding table state.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ..embedding.embedding_table import CollisionlessEmbeddingTable


class Checkpoint:
    """
    Periodic snapshot and restore for Monolith's training PS.

    Parameters
    ----------
    checkpoint_dir : str or Path
        Directory to write checkpoints into.
    snapshot_every_seconds : float
        Minimum elapsed seconds between automatic snapshots.
        Default = 86400 (1 day, as in the paper).
    keep_last_n : int
        Maximum number of checkpoint versions to retain on disk.
    """

    def __init__(
        self,
        checkpoint_dir: str = "./checkpoints",
        snapshot_every_seconds: float = 86400.0,
        keep_last_n: int = 3,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_every_seconds = snapshot_every_seconds
        self.keep_last_n = keep_last_n
        self._last_snapshot_time: Optional[float] = None
        self._snapshot_count = 0

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        model: nn.Module,
        embedding_table: CollisionlessEmbeddingTable,
        step: int,
        force: bool = False,
    ) -> Optional[Path]:
        """
        Save a snapshot if enough time has elapsed (or if *force* is True).

        Returns the path of the saved checkpoint, or None if skipped.
        """
        now = time.time()
        if not force:
            if self._last_snapshot_time is not None:
                elapsed = now - self._last_snapshot_time
                if elapsed < self.snapshot_every_seconds:
                    return None

        tag = f"step_{step:08d}"
        ckpt_path = self.checkpoint_dir / tag
        ckpt_path.mkdir(exist_ok=True)

        # Dense model weights
        torch.save(model.state_dict(), ckpt_path / "model.pt")

        # Embedding table (JSON — supports arbitrary key types)
        emb_state = embedding_table.state_dict()
        with open(ckpt_path / "embedding_table.json", "w") as f:
            json.dump(emb_state, f)

        # Metadata
        meta = {
            "step": step,
            "timestamp": now,
            "snapshot_count": self._snapshot_count,
        }
        with open(ckpt_path / "meta.json", "w") as f:
            json.dump(meta, f)

        self._last_snapshot_time = now
        self._snapshot_count += 1

        # Prune old checkpoints
        self._prune()

        return ckpt_path

    # ------------------------------------------------------------------
    # Restore
    # ------------------------------------------------------------------

    def restore(
        self,
        model: nn.Module,
        embedding_table: CollisionlessEmbeddingTable,
        step: Optional[int] = None,
        device: str = "cpu",
    ) -> int:
        """
        Restore the latest (or a specific) checkpoint.

        Parameters
        ----------
        step : int or None
            If None, restore the most recent checkpoint.

        Returns
        -------
        int : the step from which restoration occurred.
        """
        ckpt_path = self._find_checkpoint(step)
        if ckpt_path is None:
            raise FileNotFoundError("No checkpoint found in " + str(self.checkpoint_dir))

        # Dense model weights
        model_state = torch.load(ckpt_path / "model.pt", map_location=device)
        model.load_state_dict(model_state)

        # Embedding table
        with open(ckpt_path / "embedding_table.json") as f:
            emb_state = json.load(f)
        embedding_table.load_state_dict(emb_state)

        with open(ckpt_path / "meta.json") as f:
            meta = json.load(f)

        return meta["step"]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_checkpoint(self, step: Optional[int]) -> Optional[Path]:
        checkpoints = sorted(self.checkpoint_dir.glob("step_*"))
        if not checkpoints:
            return None
        if step is None:
            return checkpoints[-1]
        target = f"step_{step:08d}"
        matches = [p for p in checkpoints if p.name == target]
        return matches[0] if matches else None

    def _prune(self) -> None:
        checkpoints = sorted(self.checkpoint_dir.glob("step_*"))
        while len(checkpoints) > self.keep_last_n:
            oldest = checkpoints.pop(0)
            for f in oldest.iterdir():
                f.unlink()
            oldest.rmdir()

    @property
    def snapshot_count(self) -> int:
        return self._snapshot_count

    def list_checkpoints(self) -> list:
        return sorted(str(p) for p in self.checkpoint_dir.glob("step_*"))
