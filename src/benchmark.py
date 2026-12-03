"""So sánh thuật toán phân cụm phân cấp tự cài đặt với các mô hình chuẩn."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split

from src.hierarchical import ManualHierarchicalClustering
from src.metrics import evaluate_clustering, run_timed_experiment


def _validate_features(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X phải là mảng 2 chiều; nhận được hình dạng {X.shape}.")
    if len(X) == 0 or X.shape[1] == 0:
        raise ValueError("X phải có ít nhất một mẫu và một đặc trưng.")
    if not np.isfinite(X).all():
        raise ValueError("X chỉ được chứa giá trị hữu hạn, không có NaN hoặc vô cực.")
    return X


def run_scaling_benchmark(
    X: np.ndarray,
    sample_sizes: tuple[int, ...] | list[int] = (300, 600, 1200, 2500, 5000),
    n_clusters: int = 4,
    stratify_labels: np.ndarray | pd.Series | None = None,
    random_state: int = 42,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """So sánh thời gian chạy và các chỉ số nội tại (không dùng ARI) theo kích thước mẫu."""
    X = _validate_features(X)
    if not sample_sizes:
        raise ValueError("sample_sizes phải chứa ít nhất một kích thước mẫu.")
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1:
        raise ValueError("n_clusters phải là số nguyên dương.")
    sizes = list(sample_sizes)
    if any(not isinstance(n, (int, np.integer)) or n < 2 for n in sizes):
        raise ValueError("Mỗi kích thước mẫu phải là số nguyên không nhỏ hơn 2.")
    if any(n > len(X) for n in sizes):
        raise ValueError(f"Có kích thước mẫu yêu cầu vượt quá số dòng của X ({len(X)}).")
    if any(n < n_clusters for n in sizes):
        raise ValueError("n_clusters không được lớn hơn bất kỳ kích thước mẫu nào.")
    if stratify_labels is not None:
        stratify_labels = np.asarray(stratify_labels)
        if stratify_labels.ndim != 1 or len(stratify_labels) != len(X):
            raise ValueError("stratify_labels phải là mảng 1 chiều, có một nhãn cho mỗi dòng của X.")

    print("=== 1. SO SÁNH THỜI GIAN & CHỈ SỐ NỘI TẠI THEO KÍCH THƯỚC MẪU (MANUAL VS SKLEARN) ===")
    records = []
    rng = np.random.default_rng(random_state)

    for n in sizes:
        if n == len(X):
            X_sub = X
        elif stratify_labels is not None:
            X_sub, _ = train_test_split(
                X,
                train_size=n,
                stratify=stratify_labels,
                random_state=random_state,
            )
        else:
            idx = rng.choice(len(X), size=n, replace=False)
            X_sub = X[idx]

        man_model = ManualHierarchicalClustering(n_clusters=n_clusters, linkage="ward", metric="euclidean")
        labels_man, t_man = run_timed_experiment(man_model.fit_predict, X_sub)
        sk_model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward", metric="euclidean")
        labels_sk, t_sk = run_timed_experiment(sk_model.fit_predict, X_sub)

        sil_man = round(float(silhouette_score(X_sub, labels_man)), 4)
        sil_sk = round(float(silhouette_score(X_sub, labels_sk)), 4)
        dbi_man = round(float(davies_bouldin_score(X_sub, labels_man)), 4)
        dbi_sk = round(float(davies_bouldin_score(X_sub, labels_sk)), 4)
        chi_man = round(float(calinski_harabasz_score(X_sub, labels_man)), 2)
        chi_sk = round(float(calinski_harabasz_score(X_sub, labels_sk)), 2)
        slowdown = round(t_man / max(t_sk, 1e-6), 1)

        print(
            f"N={n:4d} | Manual: {t_man:6.3f}s (Sil={sil_man:.4f}, DBI={dbi_man:.4f}) "
            f"| Sklearn: {t_sk:6.3f}s (Sil={sil_sk:.4f}, DBI={dbi_sk:.4f}) | Chậm hơn: {slowdown:5.1f}x"
        )
        records.append({
            "n_samples": n,
            "manual_runtime_sec": t_man,
            "sklearn_runtime_sec": t_sk,
            "slowdown_factor": slowdown,
            "manual_silhouette": sil_man,
            "sklearn_silhouette": sil_sk,
            "manual_dbi": dbi_man,
            "sklearn_dbi": dbi_sk,
            "manual_chi": chi_man,
            "sklearn_chi": chi_sk,
        })

    result = pd.DataFrame(records)
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_path / "benchmark_scaling.csv", index=False)
    return result


def run_metrics_benchmark(
    X: np.ndarray,
    k_values: tuple[int, ...] | list[int] = (4, 5, 6),
    dbscan_configs: tuple[tuple[str, float, int], ...] | list[tuple[str, float, int]] = (
        ("euclidean", 0.8, 15),
        ("euclidean", 1.0, 15),
        ("cosine", 0.08, 15),
    ),
    random_state: int = 42,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Đánh giá phân cụm phân cấp tự cài đặt và các mô hình K-Means/DBSCAN.

    Lưu ý: Với ManualHCA, `runtime_sec` là thời gian dựng cây phân cấp (`fit`)
    một lần trên X và được dùng chung cho các mức cắt `K` trong `k_values`.
    """
    X = _validate_features(X)
    if len(X) < 2:
        raise ValueError("Cần ít nhất hai mẫu để thực hiện phân cụm.")
    if not k_values:
        raise ValueError("k_values phải chứa ít nhất một số lượng cụm.")
    if any(not isinstance(k, (int, np.integer)) or k < 1 or k > len(X) for k in k_values):
        raise ValueError("Mỗi giá trị trong k_values phải là số nguyên từ 1 đến len(X).")

    print(f"\n=== 2. ĐÁNH GIÁ CÁC CHỈ SỐ PHÂN CỤM (N = {len(X)}) ===")
    results = []
    hca_configs = [
        ("ward", ["euclidean"]),
        ("complete", ["euclidean", "manhattan", "cosine"]),
        ("average", ["euclidean", "manhattan", "cosine"]),
        ("single", ["euclidean", "cosine"]),
    ]

    for linkage, metrics in hca_configs:
        for metric in metrics:
            model = ManualHierarchicalClustering(n_clusters=k_values[0], linkage=linkage, metric=metric)
            _, fit_time = run_timed_experiment(model.fit, X)
            print(f"[HCA] linkage={linkage:<8} | metric={metric:<9} | fit_time={fit_time:.4f}s")
            for k in k_values:
                labels = model.get_labels(n_clusters=k)
                results.append({
                    "model": "ManualHCA",
                    "linkage": linkage,
                    "metric": metric,
                    "params": f"K={k}",
                    "runtime_sec": fit_time,
                    **evaluate_clustering(X, labels),
                })

    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels, runtime = run_timed_experiment(model.fit_predict, X)
        results.append({
            "model": "K-Means",
            "linkage": "-",
            "metric": "euclidean",
            "params": f"K={k}",
            "runtime_sec": runtime,
            **evaluate_clustering(X, labels),
        })

    for metric, eps, min_samples in dbscan_configs:
        if eps <= 0 or min_samples < 1:
            raise ValueError("eps của DBSCAN phải dương và min_samples phải ít nhất bằng 1.")
        model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        labels, runtime = run_timed_experiment(model.fit_predict, X)
        results.append({
            "model": "DBSCAN",
            "linkage": "-",
            "metric": metric,
            "params": f"eps={eps}, min={min_samples}",
            "runtime_sec": runtime,
            **evaluate_clustering(X, labels),
        })

    result = pd.DataFrame(results)
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_path / "benchmark_metrics.csv", index=False)
        print("Đã lưu benchmark_metrics.csv")
    return result


def is_non_degenerate(row: pd.Series, n_total: int | None = None, max_ratio: float = 0.75) -> bool:
    """Kiểm tra kết quả có ít nhất hai cụm và không có cụm nào chiếm ưu thế."""
    try:
        n_clusters = int(row["n_clusters"])
        noise_ratio = float(row["noise_ratio"])
        cluster_sizes = str(row["cluster_sizes"]).strip()
        if n_clusters < 2 or not 0 <= noise_ratio < 1 or not 0 < max_ratio <= 1 or not cluster_sizes:
            return False
        if n_total is not None and n_total <= 0:
            return False
        sizes = [int(s) for s in cluster_sizes.split(" | ")]
        if len(sizes) != n_clusters or any(s <= 0 for s in sizes):
            return False
        largest_cluster = sizes[0]
        valid_points = sum(sizes)
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    return valid_points > 0 and (largest_cluster / valid_points) <= max_ratio
