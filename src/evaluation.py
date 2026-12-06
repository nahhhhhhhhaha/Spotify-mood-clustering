"""Kiểm tra cấu trúc cụm và xếp hạng kết quả thực nghiệm phân cụm."""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler


class ClusteringEvaluationFramework:
    """Đánh giá tính hợp lệ, chỉ số nội tại, thời gian chạy và xếp hạng mô hình."""

    DEFAULT_WEIGHTS = {
        "silhouette": 0.40,
        "davies_bouldin": 0.30,
        "calinski_harabasz": 0.30,
    }

    def __init__(
        self,
        max_noise_ratio: float = 0.30,
        max_dominant_cluster_ratio: float = 0.75,
        weights: dict | None = None,
    ):
        if not 0 <= max_noise_ratio <= 1:
            raise ValueError("max_noise_ratio phải nằm trong khoảng từ 0 đến 1.")
        if not 0 < max_dominant_cluster_ratio <= 1:
            raise ValueError("max_dominant_cluster_ratio phải nằm trong khoảng (0, 1].")
        self.max_noise_ratio = max_noise_ratio
        self.max_dominant_cluster_ratio = max_dominant_cluster_ratio
        self.weights = dict(self.DEFAULT_WEIGHTS if weights is None else weights)
        if set(self.weights) != set(self.DEFAULT_WEIGHTS):
            raise ValueError(f"weights phải chứa chính xác các khóa sau: {tuple(self.DEFAULT_WEIGHTS)}.")
        if any(not np.isfinite(value) or value < 0 for value in self.weights.values()):
            raise ValueError("Các trọng số phải hữu hạn và không âm.")
        weight_total = sum(self.weights.values())
        if weight_total <= 0:
            raise ValueError("Ít nhất một trọng số phải lớn hơn 0.")
        self.weights = {key: value / weight_total for key, value in self.weights.items()}
        self.records: list[dict] = []

    def _check_structural_sanity(self, counts: np.ndarray, noise_ratio: float) -> tuple[bool, str]:
        if len(counts) < 2:
            return False, "FAIL: Có ít hơn 2 cụm hợp lệ"
        if noise_ratio > self.max_noise_ratio:
            return False, f"FAIL: Tỷ lệ nhiễu quá cao ({noise_ratio:.1%} > {self.max_noise_ratio:.0%})"
        dominant_ratio = float(np.max(counts) / np.sum(counts))
        if dominant_ratio > self.max_dominant_cluster_ratio:
            return False, f"FAIL: Cụm lớn nhất chiếm tỷ lệ quá cao ({dominant_ratio:.1%} > {self.max_dominant_cluster_ratio:.0%})"
        return True, "PASS"

    def evaluate_single(self, model_name: str, params: str, X: np.ndarray, fit_predict_fn) -> dict:
        """Huấn luyện một mô hình và trả về kết quả đánh giá cấu trúc, hình học."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2 chiều; nhận được hình dạng {X.shape}.")
        if len(X) == 0 or X.shape[1] == 0:
            raise ValueError("X phải có ít nhất một mẫu và một đặc trưng.")
        if not np.isfinite(X).all():
            raise ValueError("X chỉ được chứa giá trị hữu hạn, không có NaN hoặc vô cực.")

        start = time.perf_counter()
        labels = np.asarray(fit_predict_fn(X))
        runtime = time.perf_counter() - start
        if labels.ndim != 1 or len(labels) != len(X):
            raise ValueError("fit_predict_fn phải trả về mảng nhãn 1 chiều, mỗi dòng X có một nhãn.")

        valid_mask = labels != -1
        X_valid, labels_valid = X[valid_mask], labels[valid_mask]
        noise_ratio = 1.0 - float(np.mean(valid_mask))
        unique_clusters, counts = np.unique(labels_valid, return_counts=True)
        n_clusters = len(unique_clusters)
        sorted_counts = sorted(counts.tolist(), reverse=True)
        is_valid, status_msg = self._check_structural_sanity(counts, noise_ratio)

        if n_clusters >= 2 and len(X_valid) > n_clusters:
            silhouette = float(silhouette_score(X_valid, labels_valid))
            dbi = float(davies_bouldin_score(X_valid, labels_valid))
            chi = float(calinski_harabasz_score(X_valid, labels_valid))
        else:
            silhouette = dbi = chi = np.nan

        record = {
            "model": model_name,
            "params": params,
            "sanity_status": status_msg,
            "is_valid": is_valid,
            "n_clusters": n_clusters,
            "noise_ratio": round(noise_ratio, 4),
            "balance_ratio": round(float(np.min(counts) / np.max(counts)), 4) if n_clusters else 0.0,
            "silhouette": round(silhouette, 4) if np.isfinite(silhouette) else np.nan,
            "davies_bouldin": round(dbi, 4) if np.isfinite(dbi) else np.nan,
            "calinski_harabasz": round(chi, 2) if np.isfinite(chi) else np.nan,
            "runtime_sec": round(runtime, 4),
            "cluster_sizes": " | ".join(map(str, sorted_counts)),
        }
        self.records.append(record)
        return record

    def build_leaderboard(self) -> pd.DataFrame:
        """Chuẩn hóa các chỉ số nội tại và xếp hạng những cấu hình hợp lệ."""
        if not self.records:
            return pd.DataFrame()

        result = pd.DataFrame(self.records).copy()
        result["composite_score"] = np.nan
        metric_columns = ["silhouette", "davies_bouldin", "calinski_harabasz"]
        valid_mask = result["is_valid"] & np.isfinite(result[metric_columns]).all(axis=1)
        valid = result.loc[valid_mask]

        if len(valid) == 1:
            result.loc[valid.index, "composite_score"] = 100.0
        elif len(valid) > 1:
            scaler = MinMaxScaler()
            normalized = scaler.fit_transform(valid[metric_columns])
            scores = (
                self.weights["silhouette"] * normalized[:, 0]
                + self.weights["davies_bouldin"] * (1.0 - normalized[:, 1])
                + self.weights["calinski_harabasz"] * normalized[:, 2]
            ) * 100
            result.loc[valid.index, "composite_score"] = np.round(scores, 2)

        return result.sort_values(
            by=["is_valid", "composite_score"], ascending=[False, False], na_position="last"
        ).reset_index(drop=True)
