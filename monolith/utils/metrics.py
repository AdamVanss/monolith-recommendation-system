"""
Evaluation metrics used in the paper (primarily AUC).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    """
    Compute Area Under the ROC Curve.

    Returns NaN if only one class is present (can't compute AUC).
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, probs))


def evaluate_model(
    model,
    embedding_table,
    batches,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Evaluate *model* over a list of batches.

    Parameters
    ----------
    model : BaseRecommendationModel
    embedding_table : CollisionlessEmbeddingTable
    batches : list of (feature_ids_batch, labels, dense_features)
    device : str

    Returns
    -------
    dict with 'auc' and 'loss' keys.
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    all_labels: List[float] = []
    all_probs: List[float] = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for feature_ids_batch, labels, dense_features in batches:
            batch_size = len(labels)
            n_fields = len(feature_ids_batch)
            emb_np = np.zeros(
                (batch_size, n_fields, embedding_table.embedding_dim), dtype=np.float32
            )
            for f_idx, field_ids in enumerate(feature_ids_batch):
                emb_np[:, f_idx, :] = embedding_table.lookup(field_ids)

            emb_t = torch.tensor(emb_np, device=device)
            label_t = torch.tensor(labels, dtype=torch.float32, device=device)
            dense_t = (
                torch.tensor(dense_features, dtype=torch.float32, device=device)
                if dense_features is not None
                else None
            )

            logits = model(emb_t, dense_t)
            loss = F.binary_cross_entropy_with_logits(logits, label_t)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_labels.extend(labels.tolist())
            all_probs.extend(probs.tolist())
            total_loss += loss.item()
            n_batches += 1

    return {
        "auc": compute_auc(np.array(all_labels), np.array(all_probs)),
        "loss": total_loss / max(1, n_batches),
    }
