"""Manual implementation of Agglomerative Hierarchical Clustering.

Supports four linkage criteria:
- single:   min_{a in A, b in B} d(a, b)
- complete: max_{a in A, b in B} d(a, b)
- average:  (1 / (|A| * |B|)) * sum_{a in A, b in B} d(a, b)
- ward:     minimizes increase in total within-cluster sum of squares (SSE)

Supports three distance metrics:
- euclidean (L2 norm): sqrt(sum((x - y)^2))
- manhattan / l1 (L1 norm): sum(|x - y|)
- cosine: 1 - (x . y) / (||x||_2 * ||y||_2)
"""

from __future__ import annotations

import numpy as np


VALID_LINKAGES = ("single", "complete", "average", "ward")
VALID_METRICS = ("euclidean", "manhattan", "l1", "cosine")


def _normalize_metric(metric: str) -> str:
    metric_lower = metric.lower()
    if metric_lower not in VALID_METRICS:
        raise ValueError(f"metric must be one of {VALID_METRICS}, got '{metric}'.")
    return "manhattan" if metric_lower == "l1" else metric_lower


def compute_distance_matrix(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Compute pairwise distance matrix of shape (n_samples, n_samples).

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    metric : {'euclidean', 'manhattan', 'l1', 'cosine'}, default='euclidean'
    """
    X = np.asarray(X, dtype=float)
    canonical_metric = _normalize_metric(metric)

    if canonical_metric == "euclidean":
        diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
    elif canonical_metric == "manhattan":
        diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
        dist_matrix = np.sum(np.abs(diff), axis=-1)
    else:  # cosine
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        X_normalized = X / safe_norms
        cosine_sim = np.clip(X_normalized @ X_normalized.T, -1.0, 1.0)
        dist_matrix = np.maximum(1.0 - cosine_sim, 0.0)
        np.fill_diagonal(dist_matrix, 0.0)

    return dist_matrix


class ManualHierarchicalClustering:
    """Agglomerative Hierarchical Clustering implemented from scratch using NumPy.

    Parameters
    ----------
    n_clusters : int, default=6
        Number of clusters to extract when calling `fit_predict`
        (default 6 matches the 6 `playlist_genre` categories in spotify_songs.csv).
    linkage : {'single', 'complete', 'average', 'ward'}, default='ward'
        Linkage criterion used to compute inter-cluster distances.
    metric : {'euclidean', 'manhattan', 'l1', 'cosine'}, default='euclidean'
        Distance metric used to compute the initial pairwise distance matrix.
        Note: 'ward' linkage only supports 'euclidean'.
    """

    def __init__(
        self,
        n_clusters: int = 6,
        linkage: str = "ward",
        metric: str = "euclidean",
    ) -> None:
        if linkage not in VALID_LINKAGES:
            raise ValueError(f"linkage must be one of {VALID_LINKAGES}, got '{linkage}'.")
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")

        canonical_metric = _normalize_metric(metric)
        if linkage == "ward" and canonical_metric != "euclidean":
            raise ValueError("Ward linkage only supports 'euclidean' metric.")

        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = canonical_metric
        self.n_samples_: int = 0
        self.linkage_matrix_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ManualHierarchicalClustering":
        """Build the full agglomerative merge tree on feature matrix X."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X.shape}.")

        n = X.shape[0]
        if n < 2:
            raise ValueError("Need at least 2 samples to perform hierarchical clustering.")
        if self.n_clusters > n:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed n_samples ({n}).")

        self.n_samples_ = n

        # Initial pairwise distances between singleton clusters 0..n-1.
        # Note: For Ward linkage, sqrt(2 * 1 * 1 / (1 + 1)) * ||x_i - x_j|| = ||x_i - x_j||,
        # so the initial distance matrix is also Euclidean distance.
        dist = compute_distance_matrix(X, metric=self.metric)
        np.fill_diagonal(dist, np.inf)

        # Track active cluster slots: slot idx -> (global_cluster_id, cluster_size)
        active_ids = list(range(n))
        cluster_sizes = np.ones(n, dtype=int)
        active_mask = np.ones(n, dtype=bool)

        linkage_rows = []
        next_cluster_id = n

        for _ in range(n - 1):
            # Mask inactive rows/cols with inf so we only pick among active clusters
            masked_dist = dist.copy()
            masked_dist[~active_mask, :] = np.inf
            masked_dist[:, ~active_mask] = np.inf

            # Find closest pair of active clusters (i, j)
            flat_idx = int(np.argmin(masked_dist))
            i, j = divmod(flat_idx, n)
            if i > j:
                i, j = j, i
            min_dist = float(masked_dist[i, j])

            id_i, id_j = active_ids[i], active_ids[j]
            size_i, size_j = int(cluster_sizes[i]), int(cluster_sizes[j])
            new_size = size_i + size_j

            # Record merge step: [cluster_1, cluster_2, distance, new_cluster_size]
            c1, c2 = (id_i, id_j) if id_i < id_j else (id_j, id_i)
            linkage_rows.append([c1, c2, min_dist, new_size])

            # Update distances from the merged cluster (stored in slot i) to all other active slots k
            for k in range(n):
                if not active_mask[k] or k == i or k == j:
                    continue

                d_ik = dist[i, k]
                d_jk = dist[j, k]
                size_k = int(cluster_sizes[k])

                if self.linkage == "single":
                    new_d = min(d_ik, d_jk)
                elif self.linkage == "complete":
                    new_d = max(d_ik, d_jk)
                elif self.linkage == "average":
                    new_d = (size_i * d_ik + size_j * d_jk) / new_size
                elif self.linkage == "ward":
                    # Lance-Williams recurrence for Ward's minimum variance distance
                    numerator = (
                        (size_i + size_k) * (d_ik ** 2)
                        + (size_j + size_k) * (d_jk ** 2)
                        - size_k * (min_dist ** 2)
                    )
                    new_d = float(np.sqrt(max(numerator, 0.0) / (new_size + size_k)))

                dist[i, k] = new_d
                dist[k, i] = new_d

            # Slot i now represents the newly merged cluster; slot j is deactivated
            active_ids[i] = next_cluster_id
            cluster_sizes[i] = new_size
            dist[i, i] = np.inf
            active_mask[j] = False
            next_cluster_id += 1

        self.linkage_matrix_ = np.array(linkage_rows, dtype=float)
        self.labels_ = self.get_labels(self.n_clusters)
        return self

    def get_labels(self, n_clusters: int | None = None) -> np.ndarray:
        """Cut the fitted merge tree to obtain `n_clusters` flat cluster labels (0..k-1)."""
        if self.linkage_matrix_ is None:
            raise RuntimeError("Model has not been fitted yet. Call `fit(X)` first.")

        k = self.n_clusters if n_clusters is None else n_clusters
        if k < 1 or k > self.n_samples_:
            raise ValueError(f"n_clusters must be between 1 and {self.n_samples_}, got {k}.")

        # Initially each sample is its own cluster
        clusters: dict[int, list[int]] = {idx: [idx] for idx in range(self.n_samples_)}

        # Perform the first (n_samples - k) merges from linkage_matrix_
        n_merges = self.n_samples_ - k
        for step in range(n_merges):
            c1 = int(self.linkage_matrix_[step, 0])
            c2 = int(self.linkage_matrix_[step, 1])
            new_id = self.n_samples_ + step
            clusters[new_id] = clusters.pop(c1) + clusters.pop(c2)

        labels = np.empty(self.n_samples_, dtype=int)
        for cluster_label, member_indices in enumerate(clusters.values()):
            labels[member_indices] = cluster_label

        return labels

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit the model on X and return cluster labels."""
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_