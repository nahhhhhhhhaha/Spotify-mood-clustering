import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


class ClusteringEvaluationFramework:
    """
    Framework đánh giá toàn diện cho bài toán phân cụm không giám sát theo 4 trụ cột:
      1. Structural Sanity Gate (Chống suy biến / Chaining effect / Nhiễu quá mức)
      2. Internal Geometric Validation (Silhouette, Davies-Bouldin, Calinski-Harabasz)
      3. Domain Alignment & Stability (NMI với Genre & Subsample ARI)
      4. Computational Efficiency & Composite Leaderboard (Runtime & Điểm tổng hợp)
    """

    def __init__(
        self,
        max_noise_ratio: float = 0.30,
        max_dominant_cluster_ratio: float = 0.75,
        weights: dict | None = None,
    ):
        self.max_noise_ratio = max_noise_ratio
        self.max_dominant_cluster_ratio = max_dominant_cluster_ratio
        self.weights = weights or {
            "silhouette": 0.40,
            "davies_bouldin": 0.30,
            "calinski_harabasz": 0.30,
        }
        self.records: list[dict] = []

    def _check_structural_sanity(self, counts: np.ndarray, noise_ratio: float) -> tuple[bool, str]:
        """Trụ cột 1: Cổng kiểm tra tính hợp lệ cấu trúc cụm."""
        if len(counts) < 2:
            return False, "FAIL: < 2 cụm hợp lệ"
        if noise_ratio > self.max_noise_ratio:
            return False, f"FAIL: Nhiễu quá cao ({noise_ratio:.1%} > {self.max_noise_ratio:.0%})"
        dominant_ratio = np.max(counts) / np.sum(counts)
        if dominant_ratio > self.max_dominant_cluster_ratio:
            return False, f"FAIL: Chaining effect (1 cụm chiếm {dominant_ratio:.1%})"
        return True, "PASS"

    def evaluate_single(
        self,
        model_name: str,
        params: str,
        X: np.ndarray,
        fit_predict_fn,
        reference_labels: np.ndarray | None = None,
        check_stability: bool = False,
        random_state: int = 42,
    ) -> dict:
        """Chạy và đánh giá một cấu hình mô hình trên toàn bộ các trụ cột."""
        start = time.perf_counter()
        labels = fit_predict_fn(X)
        runtime = time.perf_counter() - start

        # Tách điểm nhiễu (-1) của DBSCAN
        valid_mask = labels != -1
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]
        noise_ratio = 1.0 - (np.sum(valid_mask) / len(labels))

        unique_clusters, counts = np.unique(labels_valid, return_counts=True)
        n_clusters = len(unique_clusters)
        sorted_counts = sorted(counts.tolist(), reverse=True)
        size_str = " | ".join(map(str, sorted_counts))
        balance_ratio = round(float(np.min(counts) / np.max(counts)), 4) if n_clusters > 0 else 0.0

        # Trụ cột 1: Sanity Check
        is_valid, status_msg = self._check_structural_sanity(counts, noise_ratio)

        # Trụ cột 2: Internal Geometric Metrics
        if n_clusters >= 2 and len(X_valid) > n_clusters:
            sil = float(silhouette_score(X_valid, labels_valid))
            dbi = float(davies_bouldin_score(X_valid, labels_valid))
            chi = float(calinski_harabasz_score(X_valid, labels_valid))
        else:
            sil, dbi, chi = np.nan, np.nan, np.nan

        # Trụ cột 3a: External Alignment với nhãn tham chiếu (playlist_genre)
        nmi_ref = np.nan
        if reference_labels is not None and n_clusters >= 2:
            nmi_ref = float(normalized_mutual_info_score(reference_labels[valid_mask], labels_valid))

        # Trụ cột 3b: Subsample Stability (ARI khi chạy lại trên 80% dữ liệu)
        stability_ari = np.nan
        if check_stability and n_clusters >= 2:
            rng = np.random.default_rng(random_state)
            sub_idx = np.sort(rng.choice(len(X), size=int(0.8 * len(X)), replace=False))
            sub_labels = fit_predict_fn(X[sub_idx])
            stability_ari = float(adjusted_rand_score(labels[sub_idx], sub_labels))

        record = {
            "model": model_name,
            "params": params,
            "sanity_status": status_msg,
            "is_valid": is_valid,
            "n_clusters": n_clusters,
            "noise_ratio": round(noise_ratio, 4),
            "balance_ratio": balance_ratio,
            "silhouette": round(sil, 4) if not np.isnan(sil) else np.nan,
            "davies_bouldin": round(dbi, 4) if not np.isnan(dbi) else np.nan,
            "calinski_harabasz": round(chi, 2) if not np.isnan(chi) else np.nan,
            "nmi_genre": round(nmi_ref, 4) if not np.isnan(nmi_ref) else np.nan,
            "stability_ari": round(stability_ari, 4) if not np.isnan(stability_ari) else np.nan,
            "runtime_sec": round(runtime, 4),
            "cluster_sizes": size_str,
        }
        self.records.append(record)
        return record

    def build_leaderboard(self) -> pd.DataFrame:
        """Trụ cột 4: Tính Composite Score (0-100) cho các cấu hình PASS và xếp hạng."""
        if not self.records:
            return pd.DataFrame()

        df_res = pd.DataFrame(self.records)
        df_res["composite_score"] = np.nan
        valid_df = df_res[df_res["is_valid"]].copy()

        if len(valid_df) > 1:
            scaler = MinMaxScaler()
            sil_norm = scaler.fit_transform(valid_df[["silhouette"]]).ravel()
            # Davies-Bouldin càng thấp càng tốt -> đảo ngược thang đo (1 - norm)
            dbi_norm = 1.0 - scaler.fit_transform(valid_df[["davies_bouldin"]]).ravel()
            chi_norm = scaler.fit_transform(valid_df[["calinski_harabasz"]]).ravel()

            composite = (
                self.weights["silhouette"] * sil_norm
                + self.weights["davies_bouldin"] * dbi_norm
                + self.weights["calinski_harabasz"] * chi_norm
            ) * 100
            df_res.loc[valid_df.index, "composite_score"] = np.round(composite, 2)
        elif len(valid_df) == 1:
            df_res.loc[valid_df.index, "composite_score"] = 100.0

        df_res = df_res.sort_values(
            by=["is_valid", "composite_score"], ascending=[False, False]
        ).reset_index(drop=True)
        return df_res

if __name__ == "__main__":
    from pathlib import Path
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.cluster import KMeans, DBSCAN
    from hierarchical import ManualHierarchicalClustering

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_PATH = PROJECT_ROOT / "data" / "samples" / "sampling" / "spotify_sample_5000.csv"
    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Nạp và chuẩn hóa dữ liệu
    df = pd.read_csv(DATA_PATH).drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    features = [
        "danceability", "energy", "loudness", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence", "tempo"
    ]
    df_sub, _ = train_test_split(df, train_size=800, stratify=df["playlist_genre"], random_state=42)
    df_sub = df_sub.reset_index(drop=True)

    X_sub = StandardScaler().fit_transform(df_sub[features])
    genres = df_sub["playlist_genre"].values

    # 2. Khởi tạo Framework 4 trụ cột
    fw = ClusteringEvaluationFramework(max_noise_ratio=0.30, max_dominant_cluster_ratio=0.75)

    # 3. Đánh giá các cấu hình HCA tự cài đặt (ManualHierarchicalClustering)
    hca_candidates = [
        ("ManualHCA-Ward (euc)", "ward", "euclidean", True),
        ("ManualHCA-Average (cos)", "average", "cosine", True),
        ("ManualHCA-Complete (cos)", "complete", "cosine", True),
        ("ManualHCA-Single (euc)", "single", "euclidean", False),
    ]
    for name, link, dist_metric, check_stab in hca_candidates:
        fw.evaluate_single(
            model_name=name,
            params="K=4",
            X=X_sub,
            fit_predict_fn=lambda x, l=link, m=dist_metric: ManualHierarchicalClustering(4, linkage=l, metric=m).fit_predict(x),
            reference_labels=genres,
            check_stability=check_stab,
        )

    # 4. Đánh giá mô hình đối chứng (K-Means & DBSCAN)
    fw.evaluate_single(
        "K-Means (euc)", "K=4", X_sub,
        lambda x: KMeans(4, n_init=10, random_state=42).fit_predict(x),
        reference_labels=genres, check_stability=True
    )
    fw.evaluate_single(
        "DBSCAN (euc)", "eps=1.2, min=15", X_sub,
        lambda x: DBSCAN(eps=1.2, min_samples=15).fit_predict(x),
        reference_labels=genres, check_stability=False
    )

    # 5. Xuất bảng xếp hạng Leaderboard vào outputs/
    leaderboard = fw.build_leaderboard()
    leaderboard.to_csv(OUTPUT_DIR / "evaluation_leaderboard.csv", index=False)
    print("\n=== BẢNG XẾP HẠNG ĐÁNH GIÁ MÔ HÌNH (4 TRỤ CỘT) ===")
    print(leaderboard.drop(columns=["is_valid"]).to_string(index=False))