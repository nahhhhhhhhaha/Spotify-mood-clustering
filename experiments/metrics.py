import time
import numpy as np
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict:
    """
    Đánh giá chất lượng phân cụm bằng 3 chỉ số nội tại và thống kê kích thước cụm.
    Tự động loại bỏ điểm nhiễu (-1) khi đánh giá kết quả từ DBSCAN.
    """
    valid_mask = labels != -1
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]

    noise_ratio = 1.0 - (np.sum(valid_mask) / len(labels))
    unique_clusters, counts = np.unique(labels_valid, return_counts=True)
    n_clusters = len(unique_clusters)

    sorted_counts = sorted(counts.tolist(), reverse=True)
    cluster_sizes_str = " | ".join(map(str, sorted_counts))
    size_std = float(np.std(sorted_counts)) if n_clusters > 0 else np.nan

    # Cần ít nhất 2 cụm hợp lệ và số điểm hợp lệ > số cụm
    if n_clusters < 2 or len(X_valid) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_ratio": round(float(noise_ratio), 4),
            "silhouette_score": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "cluster_sizes": cluster_sizes_str,
            "size_std": round(size_std, 2),
        }

    sil = silhouette_score(X_valid, labels_valid)
    dbi = davies_bouldin_score(X_valid, labels_valid)
    chi = calinski_harabasz_score(X_valid, labels_valid)

    return {
        "n_clusters": n_clusters,
        "noise_ratio": round(float(noise_ratio), 4),
        "silhouette_score": round(float(sil), 4),
        "davies_bouldin": round(float(dbi), 4),
        "calinski_harabasz": round(float(chi), 2),
        "cluster_sizes": cluster_sizes_str,
        "size_std": round(size_std, 2),
    }


def run_timed_experiment(fit_predict_fn, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Đo thời gian thực thi (giây) của một mô hình phân cụm."""
    start = time.perf_counter()
    labels = fit_predict_fn(X)
    elapsed = time.perf_counter() - start
    return labels, round(float(elapsed), 4)