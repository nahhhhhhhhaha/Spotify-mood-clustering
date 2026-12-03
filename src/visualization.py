"""Basic visualization utilities for Hierarchical Clustering results."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save_if_requested(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_dendrogram_manual(
    linkage_matrix: np.ndarray,
    cut_height: float | None = None,
    title: str = "Hierarchical Clustering Dendrogram",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a dendrogram directly from a (n-1, 4) linkage matrix using Matplotlib."""
    linkage_matrix = np.asarray(linkage_matrix, dtype=float)
    n_samples = linkage_matrix.shape[0] + 1

    def _get_leaf_order(root_id: int) -> list[int]:
        order: list[int] = []
        stack = [root_id]
        while stack:
            node_id = stack.pop()
            if node_id < n_samples:
                order.append(node_id)
            else:
                row = linkage_matrix[node_id - n_samples]
                stack.append(int(row[1]))
                stack.append(int(row[0]))
        return order

    root_id = 2 * n_samples - 2
    leaf_order = _get_leaf_order(root_id)

    # Map node_id -> (x_pos, y_height)
    coords: dict[int, tuple[float, float]] = {
        leaf_id: (float(pos), 0.0) for pos, leaf_id in enumerate(leaf_order)
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    for step, row in enumerate(linkage_matrix):
        c1, c2, dist = int(row[0]), int(row[1]), float(row[2])
        x1, y1 = coords[c1]
        x2, y2 = coords[c2]
        new_id = n_samples + step
        new_x = 0.5 * (x1 + x2)
        coords[new_id] = (new_x, dist)

        ax.plot([x1, x1, x2, x2], [y1, dist, dist, y2], color="steelblue", linewidth=1.2)

    if cut_height is not None:
        ax.axhline(y=cut_height, color="crimson", linestyle="--", label=f"Cut height = {cut_height:.2f}")
        ax.legend()

    ax.set_title(title)
    ax.set_xlabel("Sample Index (ordered)")
    ax.set_ylabel("Merge Distance")
    if n_samples > 40:
        ax.set_xticks([])
    else:
        ax.set_xticks(range(n_samples))
        ax.set_xticklabels(leaf_order, rotation=90, fontsize=8)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_merge_distances(
    linkage_matrix: np.ndarray,
    last_n_merges: int = 20,
    title: str = "Merge Distance per Step (Elbow Inspection)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot the last `last_n_merges` merge distances against resulting cluster counts."""
    distances = np.asarray(linkage_matrix, dtype=float)[:, 2]
    total_merges = len(distances)
    show_n = min(last_n_merges, total_merges)

    recent_distances = distances[-show_n:]
    # Number of clusters after each merge step (descending down to 1)
    n_clusters_after = np.arange(show_n, 0, -1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(n_clusters_after, recent_distances, marker="o", color="darkorange")
    ax.invert_xaxis()
    ax.set_title(title)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Merge Distance")
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    feature_indices: tuple[int, int] = (0, 1),
    feature_names: Sequence[str] | None = None,
    title: str = "Cluster Visualization (2D Feature Projection)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a 2D scatter of two selected features colored by cluster label."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    idx_x, idx_y = feature_indices

    x_label = feature_names[idx_x] if feature_names is not None else f"Feature {idx_x}"
    y_label = feature_names[idx_y] if feature_names is not None else f"Feature {idx_y}"

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(
        X[:, idx_x],
        X[:, idx_y],
        c=labels,
        cmap="tab10",
        alpha=0.75,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_cluster_genre_heatmap(
    cluster_labels: np.ndarray,
    genre_labels: Sequence[str] | pd.Series,
    title: str = "Cluster vs. Playlist Genre Alignment",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a contingency heatmap comparing discovered clusters with true `playlist_genre`."""
    ct = pd.crosstab(
        pd.Series(cluster_labels, name="Cluster"),
        pd.Series(genre_labels, name="Playlist Genre"),
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(title)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_cluster_profiles_heatmap(
    X: np.ndarray,
    cluster_labels: np.ndarray,
    feature_names: Sequence[str],
    title: str = "Mean Feature Profile per Mood Cluster (Z-score)",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot mean standardized feature values per cluster to interpret mood profiles."""
    df_prof = pd.DataFrame(X, columns=list(feature_names))
    df_prof["Cluster"] = np.asarray(cluster_labels)
    cluster_means = df_prof.groupby("Cluster").mean()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(
        cluster_means,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Mood Features")
    ax.set_ylabel("Cluster")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig
