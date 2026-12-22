from __future__ import annotations

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.utils.validation import check_is_fitted


class ReusableSearchKNN(KNeighborsRegressor):
    """Use one fixed-size neighbor search for scoring and prediction."""

    def __init__(
        self,
        n_neighbors: int = 5,
        *,
        weights: str = "uniform",
        search_neighbors: int = 31,
    ):
        super().__init__(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm="brute",
            metric="euclidean",
            n_jobs=1,
        )
        self.search_neighbors = search_neighbors

    def fit(self, X, y):
        prices = np.asarray(y, dtype=float)
        if prices.ndim != 1:
            raise ValueError("KNN expects a one-dimensional asking price target.")
        super().fit(X, prices)
        self.training_prices_ = prices.copy()
        return self

    def neighbor_pool(self, X) -> tuple[np.ndarray, np.ndarray]:
        check_is_fitted(self, "training_prices_")
        size = min(self.search_neighbors, len(self.training_prices_))
        return self.kneighbors(X, n_neighbors=max(size, self.n_neighbors))

    def predict_from_pool(
        self,
        distances: np.ndarray,
        indices: np.ndarray,
        *,
        n_neighbors: int,
        weights: str,
    ) -> np.ndarray:
        distances = distances[:, :n_neighbors]
        prices = self.training_prices_[indices[:, :n_neighbors]]
        if weights == "uniform":
            return prices.mean(axis=1)
        if weights != "distance":
            raise ValueError(f"Unsupported KNN weighting: {weights}")

        # For exact matches, only the neighbors at distance zero get a vote.
        exact = distances == 0
        votes = np.divide(1.0, distances, out=np.zeros_like(distances), where=~exact)
        matches = exact.any(axis=1)
        votes[matches] = exact[matches]
        return np.average(prices, weights=votes, axis=1)

    def predict(self, X) -> np.ndarray:
        return self.predict_from_pool(
            *self.neighbor_pool(X), n_neighbors=self.n_neighbors, weights=self.weights
        )
