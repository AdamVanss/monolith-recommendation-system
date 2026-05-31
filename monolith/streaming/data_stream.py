"""
Mock streaming data primitives (Section 2.2.1 of the paper).

In production, Monolith uses Kafka queues:
  - User action log Kafka: click, like, convert events
  - Feature Kafka: feature vectors keyed by request ID

This module provides in-memory equivalents for simulation and testing.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional


@dataclass
class UserAction:
    """A user interaction event (click, like, convert, etc.)."""

    request_id: str
    user_id: int
    item_id: int
    action_type: str        # "click" | "like" | "convert" | "skip"
    timestamp: float = field(default_factory=time.time)

    @property
    def label(self) -> int:
        return 1 if self.action_type in ("click", "like", "convert") else 0


@dataclass
class FeatureRecord:
    """Feature vector associated with one serving request."""

    request_id: str
    user_id: int
    item_id: int
    extra_feature_ids: List[int]
    dense_features: Optional[List[float]]
    timestamp: float = field(default_factory=time.time)


@dataclass
class RecommendationExample:
    """A joined training example ready for the model."""

    user_id: int
    item_id: int
    extra_feature_ids: List[int]
    dense_features: Optional[List[float]]
    label: int
    timestamp: float


class DataStream:
    """
    Simulates a stream of recommendation training examples.

    Generates synthetic (user_id, item_id, label) tuples with an
    optionally non-stationary distribution (concept drift simulation).

    Parameters
    ----------
    n_users : int
    n_items : int
    n_extra_features : int
        Number of extra sparse feature IDs (context features, etc.).
    n_dense : int
        Number of dense feature dimensions.
    positive_rate : float
        Base rate of positive labels before negative sampling.
    concept_drift_period : int or None
        If set, shifts the popular-item distribution every N examples.
    seed : int
    """

    def __init__(
        self,
        n_users: int = 10_000,
        n_items: int = 5_000,
        n_extra_features: int = 0,
        n_dense: int = 0,
        positive_rate: float = 0.2,
        concept_drift_period: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.n_extra_features = n_extra_features
        self.n_dense = n_dense
        self.positive_rate = positive_rate
        self.concept_drift_period = concept_drift_period
        self._rng = random.Random(seed)
        self._count = 0

        # Zipf-like popularity distribution over items
        self._item_weights = self._zipf_weights(n_items)
        self._user_weights = self._zipf_weights(n_users)

    # ------------------------------------------------------------------

    def stream(self, n_examples: int = 10_000) -> Generator[RecommendationExample, None, None]:
        """Yield *n_examples* synthetic training examples."""
        for _ in range(n_examples):
            self._count += 1
            if (
                self.concept_drift_period is not None
                and self._count % self.concept_drift_period == 0
            ):
                self._drift()

            user_id = self._rng.choices(range(self.n_users), weights=self._user_weights)[0]
            item_id = self._rng.choices(range(self.n_items), weights=self._item_weights)[0]
            label = 1 if self._rng.random() < self.positive_rate else 0

            extra_ids = [
                self._rng.randint(0, self.n_items * 10)
                for _ in range(self.n_extra_features)
            ]
            dense = (
                [self._rng.gauss(0, 1) for _ in range(self.n_dense)]
                if self.n_dense > 0
                else None
            )
            yield RecommendationExample(
                user_id=user_id,
                item_id=item_id,
                extra_feature_ids=extra_ids,
                dense_features=dense,
                label=label,
                timestamp=time.time(),
            )

    def _drift(self) -> None:
        """Simulate concept drift by reshuffling item popularity."""
        self._item_weights = self._zipf_weights(self.n_items)

    @staticmethod
    def _zipf_weights(n: int, alpha: float = 1.2) -> List[float]:
        weights = [1.0 / (i + 1) ** alpha for i in range(n)]
        total = sum(weights)
        return [w / total for w in weights]
