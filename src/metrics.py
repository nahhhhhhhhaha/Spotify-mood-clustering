"""Các chỉ số phân cụm và hàm hỗ trợ thực nghiệm."""

import time

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def _validate_inputs(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2:
        raise ValueError(f"X phải là mảng 2 chiều; nhận được hình dạng {X.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"labels phải là mảng 1 chiều; nhận được hình dạng {labels.shape}.")
    if len(X) == 0:
        raise ValueError("X và labels phải chứa ít nhất một mẫu.")
    if len(X) != len(labels):
        raise ValueError(f"X và labels phải có cùng số lượng mẫu ({len(X)} != {len(labels)}).")
    if not np.isfinite(X).all():
        raise ValueError("X chỉ được chứa giá trị hữu hạn, không có NaN hoặc vô cực.")
    return X, labels


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict:
    """Tính các chỉ số nội tại, bỏ qua điểm nhiễu (-1) của DBSCAN."""
    X, labels = _validate_inputs(X, labels)
    valid_mask = labels != -1
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask]

    noise_ratio = 1.0 - float(np.mean(valid_mask))
    _, counts = np.unique(labels_valid, return_counts=True)
    n_clusters = len(counts)
    sorted_counts = sorted(counts.tolist(), reverse=True)
    cluster_sizes_str = " | ".join(map(str, sorted_counts))
    size_std = float(np.std(sorted_counts)) if n_clusters else np.nan

    result = {
        "n_clusters": n_clusters,
        "noise_ratio": round(noise_ratio, 4),
        "silhouette_score": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "cluster_sizes": cluster_sizes_str,
        "size_std": round(size_std, 2) if np.isfinite(size_std) else np.nan,
    }
    # Các chỉ số này không xác định khi có dưới hai cụm hoặc mỗi mẫu hợp lệ
    # tạo thành một cụm riêng.
    if n_clusters < 2 or len(X_valid) <= n_clusters:
        return result

    result.update({
        "silhouette_score": round(float(silhouette_score(X_valid, labels_valid)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_valid, labels_valid)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_valid, labels_valid)), 2),
    })
    return result


def run_timed_experiment(fit_predict_fn, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Trả về kết quả hàm cùng thời gian thực thi tính bằng giây."""
    start = time.perf_counter()
    result = fit_predict_fn(X)
    elapsed = time.perf_counter() - start
    return result, round(float(elapsed), 4)
