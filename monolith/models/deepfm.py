"""
DeepFM — Factorization Machine + Deep Neural Network (Section 3.1 of the paper).

Architecture (Figure 6):
  sparse feature IDs
       │
  Embedding lookup (collisionless table, external)
       │
  ┌────┴──────────────────────┐
  │  FM Component             │  Deep Component (MLP)
  │  ├ 1st-order (linear)     │  ├ hidden layers
  │  └ 2nd-order interactions │  └ output
  └────┬──────────────────────┘
       └──── sum ──── output logit

Reference: Guo et al., "DeepFM", IJCAI 2017.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseRecommendationModel


class FMLayer(nn.Module):
    """
    Second-order factorisation machine component.

    Given a set of field embeddings of shape (B, F, D), computes the
    efficient pairwise interaction term:

        0.5 * [||Σ_i v_i||² - Σ_i ||v_i||²]

    which is O(kD) rather than O(k²D).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, F, D)
        sum_of_squares = x.sum(dim=1) ** 2          # (B, D)
        square_of_sums = (x ** 2).sum(dim=1)        # (B, D)
        return 0.5 * (sum_of_squares - square_of_sums).sum(dim=1)  # (B,)


class DeepFM(BaseRecommendationModel):
    """
    DeepFM model for CTR prediction.

    Parameters
    ----------
    embedding_dim : int
        Dimension of each embedding vector (matches the embedding table).
    n_fields : int
        Number of sparse feature fields (e.g. user_id, item_id, …).
    n_dense : int
        Number of continuous / dense input features (0 if none).
    mlp_dims : list of int
        Hidden layer widths for the deep component.
    dropout : float
        Dropout probability applied after each hidden layer.
    use_bn : bool
        Whether to apply BatchNorm after each hidden layer.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        n_fields: int = 2,
        n_dense: int = 0,
        mlp_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        mlp_dims = mlp_dims or [256, 128, 64]

        self.embedding_dim = embedding_dim
        self.n_fields = n_fields
        self.n_dense = n_dense

        # ------------------------------------------------------------------
        # FM components
        # ------------------------------------------------------------------
        # First-order: one bias per field
        self.fm_first_order_bias = nn.Parameter(torch.zeros(n_fields))
        self.fm = FMLayer()

        # ------------------------------------------------------------------
        # Deep (MLP) component
        # ------------------------------------------------------------------
        mlp_input_dim = n_fields * embedding_dim + n_dense
        layers: List[nn.Module] = []
        in_dim = mlp_input_dim
        for out_dim in mlp_dims:
            layers.append(nn.Linear(in_dim, out_dim))
            if use_bn:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        sparse_embeddings: torch.Tensor,
        dense_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        sparse_embeddings : (B, F, D)
        dense_features    : (B, n_dense) or None

        Returns
        -------
        logits : (B,)
        """
        # FM first-order term: sum of per-field biases weighted by embedding norms
        fm1 = (sparse_embeddings * self.fm_first_order_bias.view(1, -1, 1)).sum(
            dim=[1, 2]
        )  # (B,)

        # FM second-order term
        fm2 = self.fm(sparse_embeddings)  # (B,)

        # Deep input: flatten all embeddings + optional dense features
        deep_input = sparse_embeddings.view(sparse_embeddings.size(0), -1)  # (B, F*D)
        if dense_features is not None and self.n_dense > 0:
            deep_input = torch.cat([deep_input, dense_features], dim=1)

        deep_out = self.deep(deep_input).squeeze(1)  # (B,)

        return fm1 + fm2 + deep_out

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        sparse_embeddings: torch.Tensor,
        labels: torch.Tensor,
        dense_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Binary cross-entropy loss."""
        logits = self.forward(sparse_embeddings, dense_features)
        return F.binary_cross_entropy_with_logits(logits, labels.float())
