"""GPU-accelerated manual implementation of Agglomerative Hierarchical Clustering (PyTorch).

Uses vectorized tensor operations on CUDA (or CPU fallback) while keeping
the mathematical formulation explicit for CS115 presentation:
- Linkage criteria: 'single', 'complete', 'average', 'ward'
- Distance metrics: 'euclidean', 'manhattan' ('l1'), 'cosine'
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Sequence

import numpy as np
import torch

from src.hierarchical import VALID_LINKAGES, _normalize_metric


def get_available_devices() -> list[str]:
    """Return available CUDA devices (e.g. ['cuda:0', 'cuda:1']) or ['cpu']."""
    if torch.cuda.is_available():
        return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]
    return ["cpu"]


def compute_distance_matrix_torch(
    X: torch.Tensor,
    metric: str = "euclidean",
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute pairwise distance matrix on the tensor's device without huge 3D allocations."""
    canonical_metric = _normalize_metric(metric)
    n = X.shape[0]

    if canonical_metric == "euclidean":
        sq_norms = torch.sum(X ** 2, dim=1, keepdim=True)
        sq_dist = sq_norms + sq_norms.T - 2.0 * (X @ X.T)
        dist = torch.sqrt(torch.clamp(sq_dist, min=0.0))
        dist.fill_diagonal_(0.0)
        return dist

    if canonical_metric == "manhattan":
        dist = torch.empty((n, n), dtype=X.dtype, device=X.device)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            diff = torch.abs(X[start:end, None, :] - X[None, :, :])
            dist[start:end] = torch.sum(diff, dim=-1)
        dist.fill_diagonal_(0.0)
        return dist

    # cosine distance: 1 - (x . y) / (||x||_2 * ||y||_2)
    norms = torch.linalg.norm(X, dim=1, keepdim=True)
    safe_norms = torch.where(norms == 0.0, torch.ones_like(norms), norms)
    X_norm = X / safe_norms
    cosine_sim = torch.clamp(X_norm @ X_norm.T, min=-1.0, max=1.0)
    dist = torch.clamp(1.0 - cosine_sim, min=0.0)
    dist.fill_diagonal_(0.0)
    return dist


class ManualHierarchicalClusteringGPU:
    """Agglomerative Hierarchical Clustering implemented manually with PyTorch tensors.

    Parameters
    ----------
    n_clusters : int, default=6
        Number of clusters to extract when calling `fit_predict`.
    linkage : {'single', 'complete', 'average', 'ward'}, default='ward'
        Linkage criterion.
    metric : {'euclidean', 'manhattan', 'l1', 'cosine'}, default='euclidean'
        Distance metric ('ward' only supports 'euclidean').
    device : str, default='auto'
        Target device ('auto', 'cuda:0', 'cuda:1', 'cpu').
    dtype : torch.dtype, default=torch.float32
        Tensor precision (float32 is recommended for Kaggle T4 GPUs).
    """

    def __init__(
        self,
        n_clusters: int = 6,
        linkage: str = "ward",
        metric: str = "euclidean",
        device: str = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if linkage not in VALID_LINKAGES:
            raise ValueError(f"linkage must be one of {VALID_LINKAGES}, got '{linkage}'.")
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")

        canonical_metric = _normalize_metric(metric)
        if linkage == "ward" and canonical_metric != "euclidean":
            raise ValueError("Ward linkage only supports 'euclidean' metric.")

        if device == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = canonical_metric
        self.device = torch.device(resolved_device)
        self.dtype = dtype
        self.n_samples_: int = 0
        self.linkage_matrix_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ManualHierarchicalClusteringGPU":
        """Build the full agglomerative merge tree on GPU/CPU using vectorized updates."""
        X_np = np.asarray(X, dtype=np.float32 if self.dtype == torch.float32 else np.float64)
        if X_np.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_np.shape}.")

        n = X_np.shape[0]
        if n < 2:
            raise ValueError("Need at least 2 samples to perform hierarchical clustering.")
        if self.n_clusters > n:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed n_samples ({n}).")

        self.n_samples_ = n
        X_t = torch.tensor(X_np, dtype=self.dtype, device=self.device)

        dist = compute_distance_matrix_torch(X_t, metric=self.metric)
        inf_val = float("inf")
        dist.fill_diagonal_(inf_val)

        active_ids = list(range(n))
        cluster_sizes = torch.ones(n, dtype=self.dtype, device=self.device)
        active_mask = torch.ones(n, dtype=torch.bool, device=self.device)

        linkage_rows = []
        next_cluster_id = n

        for _ in range(n - 1):
            flat_idx = int(torch.argmin(dist).item())
            i, j = divmod(flat_idx, n)
            if i > j:
                i, j = j, i
            min_dist = float(dist[i, j].item())

            id_i, id_j = active_ids[i], active_ids[j]
            size_i = float(cluster_sizes[i].item())
            size_j = float(cluster_sizes[j].item())
            new_size = size_i + size_j

            c1, c2 = (id_i, id_j) if id_i < id_j else (id_j, id_i)
            linkage_rows.append([c1, c2, min_dist, int(new_size)])

            d_ik = torch.where(active_mask, dist[i, :], 0.0)
            d_jk = torch.where(active_mask, dist[j, :], 0.0)

            if self.linkage == "single":
                new_row = torch.minimum(d_ik, d_jk)
            elif self.linkage == "complete":
                new_row = torch.maximum(d_ik, d_jk)
            elif self.linkage == "average":
                new_row = (size_i * d_ik + size_j * d_jk) / new_size
            else:  # ward
                numerator = (
                    (size_i + cluster_sizes) * (d_ik ** 2)
                    + (size_j + cluster_sizes) * (d_jk ** 2)
                    - cluster_sizes * (min_dist ** 2)
                )
                new_row = torch.sqrt(torch.clamp(numerator, min=0.0) / (new_size + cluster_sizes))

            new_row[~active_mask] = inf_val
            new_row[i] = inf_val
            new_row[j] = inf_val

            dist[i, :] = new_row
            dist[:, i] = new_row
            dist[j, :] = inf_val
            dist[:, j] = inf_val

            active_mask[j] = False
            active_ids[i] = next_cluster_id
            cluster_sizes[i] = new_size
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


def run_configs_across_gpus(
    X: np.ndarray,
    configs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run multiple clustering configs in parallel across all available GPUs (e.g. Kaggle T4 x2)."""
    devices = get_available_devices()

    def _run_one(idx_cfg: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, cfg = idx_cfg
        device = devices[idx % len(devices)]
        start = time.perf_counter()
        model = ManualHierarchicalClusteringGPU(
            n_clusters=cfg.get("n_clusters", 6),
            linkage=cfg.get("linkage", "ward"),
            metric=cfg.get("metric", "euclidean"),
            device=device,
        )
        labels = model.fit_predict(X)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        return {
            "config": cfg,
            "device": device,
            "elapsed_sec": elapsed,
            "model": model,
            "labels": labels,
        }

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        results = list(executor.map(_run_one, enumerate(configs)))
    return results
