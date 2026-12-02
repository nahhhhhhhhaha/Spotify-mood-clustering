import sys
from pathlib import Path

# Xác định thư mục gốc Spotify-mood-clustering và thêm vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.metrics import adjusted_rand_score

from src.hierarchical import ManualHierarchicalClustering
from experiments.metrics import evaluate_clustering, run_timed_experiment
# Từ experiments/benchmark.py lùi 2 cấp để lấy thư mục gốc Spotify-mood-clustering

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "samples" / "sampling" / "spotify_sample_5000.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MOOD_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "key", "mode"
]


def load_stratified_sample(csv_path: str | Path, n_samples: int, random_state: int = 42) -> np.ndarray:
    df = pd.read_csv(csv_path).drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    df_sub, _ = train_test_split(
        df,
        train_size=n_samples,
        stratify=df["playlist_genre"],
        random_state=random_state,
    )
    return StandardScaler().fit_transform(df_sub[MOOD_FEATURES])


def run_scaling_benchmark(csv_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """So sánh thời gian chạy & độ chính xác giữa code tự viết và scikit-learn theo kích thước N."""
    print("=== 1. BENCHMARK TỐC ĐỘ & ĐỘ CHÍNH XÁC (MANUAL VS SKLEARN) ===")
    records = []
    for n in [300, 600, 1200]:
        X = load_stratified_sample(csv_path, n_samples=n)

        man_model = ManualHierarchicalClustering(n_clusters=4, linkage="ward", metric="euclidean")
        labels_man, t_man = run_timed_experiment(man_model.fit_predict, X)

        sk_model = AgglomerativeClustering(n_clusters=4, linkage="ward", metric="euclidean")
        labels_sk, t_sk = run_timed_experiment(sk_model.fit_predict, X)

        ari = round(float(adjusted_rand_score(labels_man, labels_sk)), 4)
        speedup = round(t_man / max(t_sk, 1e-6), 1)
        print(f"N={n:4d} | Manual: {t_man:7.4f}s | Sklearn: {t_sk:7.4f}s | Chênh lệch: {speedup:5.1f}x | ARI: {ari}")

        records.append({
            "n_samples": n,
            "manual_runtime_sec": t_man,
            "sklearn_runtime_sec": t_sk,
            "slowdown_factor": speedup,
            "ari_vs_sklearn": ari,
        })

    df_scale = pd.DataFrame(records)
    df_scale.to_csv(OUTPUT_DIR / "benchmark_scaling.csv", index=False)
    return df_scale


def run_metrics_benchmark(csv_path: str | Path = DATA_PATH, n_samples: int = 1000) -> pd.DataFrame:
    """Chạy toàn bộ ma trận thực nghiệm dùng ManualHierarchicalClustering + Baseline."""
    print(f"\n=== 2. BENCHMARK METRICS TOÀN BỘ MA TRẬN (N = {n_samples}) ===")
    X = load_stratified_sample(csv_path, n_samples=n_samples)
    results = []

    hca_configs = [
        ("ward", ["euclidean"]),
        ("complete", ["euclidean", "manhattan", "cosine"]),
        ("average", ["euclidean", "manhattan", "cosine"]),
        ("single", ["euclidean", "cosine"]),
    ]

    # Tối ưu: Chỉ gọi fit() 1 lần cho mỗi cặp (linkage, metric), sau đó cắt cây bằng get_labels(k)
    for linkage, metrics in hca_configs:
        for metric in metrics:
            man_hca = ManualHierarchicalClustering(n_clusters=4, linkage=linkage, metric=metric)
            _, fit_time = run_timed_experiment(man_hca.fit, X)
            print(f"[HCA] linkage={linkage:<8} | metric={metric:<9} | fit_time={fit_time:.4f}s")

            for k in [4, 5, 6]:
                labels = man_hca.get_labels(n_clusters=k)
                eval_res = evaluate_clustering(X, labels)
                results.append({
                    "model": "ManualHCA",
                    "linkage": linkage,
                    "metric": metric,
                    "params": f"K={k}",
                    "runtime_sec": fit_time,
                    **eval_res,
                })

    # Đối chứng 1: K-Means
    for k in [4, 5, 6]:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels, runtime = run_timed_experiment(km.fit_predict, X)
        eval_res = evaluate_clustering(X, labels)
        results.append({
            "model": "K-Means",
            "linkage": "-",
            "metric": "euclidean",
            "params": f"K={k}",
            "runtime_sec": runtime,
            **eval_res,
        })

    # Đối chứng 2: DBSCAN
    for metric, eps, min_s in [("euclidean", 1.2, 15), ("euclidean", 1.4, 15), ("cosine", 0.08, 15)]:
        db = DBSCAN(eps=eps, min_samples=min_s, metric=metric)
        labels, runtime = run_timed_experiment(db.fit_predict, X)
        eval_res = evaluate_clustering(X, labels)
        results.append({
            "model": "DBSCAN",
            "linkage": "-",
            "metric": metric,
            "params": f"eps={eps}, min={min_s}",
            "runtime_sec": runtime,
            **eval_res,
        })

    df_metrics = pd.DataFrame(results)
    df_metrics.to_csv(OUTPUT_DIR / "benchmark_metrics.csv", index=False)
    print("\nĐã xuất xong 'benchmark_scaling.csv' và 'benchmark_metrics.csv'!")
    return df_metrics


if __name__ == "__main__":
    run_scaling_benchmark(DATA_PATH)
    df_out = run_metrics_benchmark(DATA_PATH, n_samples=1000)
    print("\nTop 5 cấu hình có Silhouette cao nhất (loại trừ cụm suy biến > 80% dữ liệu):")

def is_non_degenerate(row, n_total=1000, max_ratio=0.8):
    if row["n_clusters"] < 2 or not row["cluster_sizes"]:
        return False
    largest_cluster = int(row["cluster_sizes"].split(" | ")[0])
    valid_points = n_total * (1.0 - row["noise_ratio"])
    return (largest_cluster / max(valid_points, 1)) <= max_ratio

valid = df_out[df_out.apply(is_non_degenerate, axis=1)].copy()
print(valid.sort_values(by="silhouette_score", ascending=False).head(5).to_string(index=False))