"""
Abstract base class for recommendation models used in Monolith.

All models must be able to:
  - Accept pre-looked-up embedding tensors plus dense features.
  - Return logits (raw scores before sigmoid).
  - Expose dense_parameters() for dense-parameter synchronisation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import torch
import torch.nn as nn


class BaseRecommendationModel(ABC, nn.Module):
    """Base class for Monolith recommendation models."""

    @abstractmethod
    def forward(
        self,
        sparse_embeddings: torch.Tensor,
        dense_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        sparse_embeddings : Tensor of shape (batch_size, n_fields, embed_dim)
            Pre-looked-up embedding vectors for each sparse feature field.
        dense_features : Tensor of shape (batch_size, n_dense) or None

        Returns
        -------
        logits : Tensor of shape (batch_size,)
        """

    def dense_parameters(self) -> List[nn.Parameter]:
        """Return only the dense (non-embedding) parameters."""
        return list(self.parameters())

    def predict_proba(
        self,
        sparse_embeddings: torch.Tensor,
        dense_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return sigmoid-calibrated probabilities."""
        with torch.no_grad():
            logits = self.forward(sparse_embeddings, dense_features)
            return torch.sigmoid(logits)
