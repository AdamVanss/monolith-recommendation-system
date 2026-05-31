"""
Negative Sampling and Log-Odds Correction (Section 2.2.2 of the paper).

Problem:
  In real-world recommendation data the positive:negative ratio is highly
  skewed (e.g. 1:1000).  Training on the raw distribution is inefficient
  and the model learns a biased estimate of p(click|user, item).

Solution:
  1. Downsample negatives at rate r  (r < 1 means we keep fraction r of negatives).
  2. After training, correct the predicted probability at serving time using
     the log-odds correction from:
     Wang et al., "Nonuniform Negative Sampling and Log Odds Correction with
     Rare Events Data", NeurIPS 2021.

Corrected probability formula (adapted for uniform downsampling):
    p_corrected = p_raw / (p_raw + (1 - p_raw) / r)

where r is the negative sub-sampling rate.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np


class NegativeSampler:
    """
    Filters a stream of training examples by downsampling negatives.

    Parameters
    ----------
    negative_sampling_rate : float
        Fraction of negative examples to *keep* (e.g. 0.01 = keep 1 %).
        Set to 1.0 to disable downsampling.
    seed : int
    """

    def __init__(
        self,
        negative_sampling_rate: float = 0.1,
        seed: int = 42,
    ) -> None:
        if not (0 < negative_sampling_rate <= 1.0):
            raise ValueError("negative_sampling_rate must be in (0, 1]")
        self.rate = negative_sampling_rate
        self._rng = random.Random(seed)
        self._n_positives = 0
        self._n_negatives_seen = 0
        self._n_negatives_kept = 0

    def should_keep(self, label: int) -> bool:
        """Return True if this example should be kept."""
        if label == 1:
            self._n_positives += 1
            return True
        self._n_negatives_seen += 1
        keep = self._rng.random() < self.rate
        if keep:
            self._n_negatives_kept += 1
        return keep

    def filter_batch(
        self,
        labels: np.ndarray,
        *arrays: np.ndarray,
    ) -> Tuple:
        """
        Remove downsampled negatives from a batch.

        Parameters
        ----------
        labels : (N,) array of 0/1
        *arrays : additional arrays of shape (N, ...) to filter in parallel

        Returns
        -------
        Filtered (labels, *arrays) tuple.
        """
        mask = np.array([self.should_keep(int(l)) for l in labels], dtype=bool)
        return (labels[mask],) + tuple(a[mask] for a in arrays)

    def stats(self) -> dict:
        total = self._n_positives + self._n_negatives_kept
        return {
            "positives": self._n_positives,
            "negatives_seen": self._n_negatives_seen,
            "negatives_kept": self._n_negatives_kept,
            "effective_rate": self._n_negatives_kept / max(1, self._n_negatives_seen),
            "total_kept": total,
        }


def log_odds_correction(
    raw_probs: np.ndarray,
    negative_sampling_rate: float,
) -> np.ndarray:
    """
    Correct predicted probabilities for negative downsampling bias.

    Parameters
    ----------
    raw_probs : array of probabilities predicted by the model
    negative_sampling_rate : r — the rate at which negatives were kept

    Returns
    -------
    Unbiased probability estimates.
    """
    if negative_sampling_rate >= 1.0:
        return raw_probs.copy()
    r = negative_sampling_rate
    corrected = raw_probs / (raw_probs + (1.0 - raw_probs) / r)
    return np.clip(corrected, 1e-9, 1 - 1e-9)
