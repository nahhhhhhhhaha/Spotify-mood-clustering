"""Manual implementation of Agglomerative Hierarchical Clustering (Optimized O(N^2)).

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


def compute_distance_matrix(
    X: np.ndarray,
    metric: str = "euclidean",
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute pairwise distance matrix of shape (n_samples, n_samples).

    Uses row-chunked differences for Euclidean and Manhattan so memory stays
    O(N^2) instead of allocating an O(N^2 * D) intermediate 3D tensor.
    """
    X = np.asarray(X, dtype=float)
    canonical_metric = _normalize_metric(metric)
    n = X.shape[0]

    if canonical_metric == "euclidean":
        dist_matrix = np.empty((n, n), dtype=float)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            diff = X[start:end, np.newaxis, :] - X[np.newaxis, :, :]
            dist_matrix[start:end] = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist_matrix, 0.0)
    elif canonical_metric == "manhattan":
        dist_matrix = np.empty((n, n), dtype=float)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            diff = X[start:end, np.newaxis, :] - X[np.newaxis, :, :]
            dist_matrix[start:end] = np.sum(np.abs(diff), axis=-1)
        np.fill_diagonal(dist_matrix, 0.0)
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

    Uses an in-place distance matrix, vectorized Lance-Williams row updates,
    and a per-row nearest-neighbor cache (nn_idx / nn_dist) to reduce runtime
    complexity from naive O(N^3) down to O(N^2) in typical/reducible cases.

    Parameters
    ----------
    n_clusters : int, default=4
        Number of clusters to extract when calling `fit_predict`
        (default 4 corresponds to 4 music mood clusters).
    linkage : {'single', 'complete', 'average', 'ward'}, default='ward'
        Linkage criterion used to compute inter-cluster distances.
    metric : {'euclidean', 'manhattan', 'l1', 'cosine'}, default='euclidean'
        Distance metric used to compute the initial pairwise distance matrix.
        Note: 'ward' linkage only supports 'euclidean'.
    """

    def __init__(
        self,
        n_clusters: int = 4,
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
        # For Ward linkage, sqrt(2 * 1 * 1 / (1 + 1)) * ||x_i - x_j|| = ||x_i - x_j||.
        dist = compute_distance_matrix(X, metric=self.metric)
        np.fill_diagonal(dist, np.inf)

        active_ids = list(range(n))
        cluster_sizes = np.ones(n, dtype=float)
        active_mask = np.ones(n, dtype=bool)

        # Nearest-neighbor cache per row: finding the global minimum takes O(N) instead of O(N^2)
        nn_idx = np.argmin(dist, axis=1)
        nn_dist = dist[np.arange(n), nn_idx]

        linkage_rows = []
        next_cluster_id = n

        for step in range(n - 1):
            # 1. Pick closest active pair (i, j) in O(N)
            i = int(np.argmin(nn_dist))
            j = int(nn_idx[i])
            if i > j:
                i, j = j, i
            min_dist = float(nn_dist[i])

            id_i, id_j = active_ids[i], active_ids[j]
            size_i = float(cluster_sizes[i])
            size_j = float(cluster_sizes[j])
            new_size = size_i + size_j

            c1, c2 = (id_i, id_j) if id_i < id_j else (id_j, id_i)
            linkage_rows.append([c1, c2, min_dist, int(new_size)])

            # 2. Vectorized Lance-Williams update for merged cluster stored in slot i (O(N))
            d_ik = np.where(active_mask, dist[i], 0.0)
            d_jk = np.where(active_mask, dist[j], 0.0)

            if self.linkage == "single":
                new_row = np.minimum(d_ik, d_jk)
            elif self.linkage == "complete":
                new_row = np.maximum(d_ik, d_jk)
            elif self.linkage == "average":
                new_row = (size_i * d_ik + size_j * d_jk) / new_size
            else:  # ward
                numerator = (
                    (size_i + cluster_sizes) * (d_ik * d_ik)
                    + (size_j + cluster_sizes) * (d_jk * d_jk)
                    - cluster_sizes * (min_dist * min_dist)
                )
                new_row = np.sqrt(np.maximum(numerator, 0.0) / (new_size + cluster_sizes))

            new_row[~active_mask] = np.inf
            new_row[i] = np.inf
            new_row[j] = np.inf

            # Update distance matrix in-place (no full matrix copy) and deactivate slot j
            dist[i, :] = new_row
            dist[:, i] = new_row
            dist[j, :] = np.inf
            dist[:, j] = np.inf

            active_mask[j] = False
            active_ids[i] = next_cluster_id
            cluster_sizes[i] = new_size
            nn_dist[j] = np.inf
            next_cluster_id += 1

            # 3. Incrementally update nearest-neighbor cache
            if step < n - 2:
                if self.linkage == "single":
                    # Single linkage satisfies d(i U j, r) = min(d(i, r), d(j, r)), so any row
                    # whose nearest neighbor was j now points to i at the exact same distance.
                    nn_idx[active_mask & (nn_idx == j)] = i
                else:
                    invalid_mask = active_mask & ((nn_idx == i) | (nn_idx == j))
                    invalid_mask[i] = False

                    better_mask = active_mask & (~invalid_mask) & (new_row < nn_dist)
                    better_mask[i] = False
                    nn_dist[better_mask] = new_row[better_mask]
                    nn_idx[better_mask] = i

                    affected_rows = np.flatnonzero(invalid_mask)
                    if len(affected_rows) > 0:
                        sub_idx = np.argmin(dist[affected_rows], axis=1)
                        nn_idx[affected_rows] = sub_idx
                        nn_dist[affected_rows] = dist[affected_rows, sub_idx]

                ni = int(np.argmin(dist[i]))
                nn_idx[i] = ni
                nn_dist[i] = dist[i, ni]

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

        clusters: dict[int, list[int]] = {idx: [idx] for idx in range(self.n_samples_)}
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
