"""Preprocessing & Sampling module (SKELETON FOR TEAMMATES).

TODO (Thành viên phụ trách Data Inspection / Preprocessing / Sampling):
Hoàn thiện các hàm bên dưới để cung cấp dữ liệu sạch, chuẩn hóa và lấy mẫu
cho module `src/hierarchical.py`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


# 6 audio features cốt lõi dùng cho bài toán phân cụm theo Mood (4 clusters)
MOOD_FEATURES: list[str] = [
    "danceability",
    "energy",
    "loudness",
    "acousticness",
    "valence",
    "tempo",
]

# 12 audio features số trong data/raw/spotify_songs.csv
AUDIO_FEATURES: list[str] = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]


def load_raw_data(filepath: str = "data/raw/spotify_songs.csv") -> pd.DataFrame:
    """TODO: Đọc file CSV dữ liệu gốc và kiểm tra sơ bộ các cột cần thiết."""
    raise NotImplementedError("TODO (Preprocessing): Cài đặt hàm load_raw_data().")


def clean_and_scale_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = AUDIO_FEATURES,
) -> tuple[np.ndarray, pd.DataFrame]:
    """TODO: Làm sạch dữ liệu (missing, duplicates) và chuẩn hóa feature matrix.

    Expected return
    ---------------
    X_scaled : np.ndarray of shape (n_samples, len(feature_cols))
        Ma trận đặc trưng số đã chuẩn hóa (ví dụ Z-score) để đưa vào `ManualHierarchicalClustering`.
    df_meta : pd.DataFrame of shape (n_samples, ...)
        Metadata đi kèm (tối thiểu nên giữ: `track_id`, `track_name`, `track_artist`, `playlist_genre`).
    """
    raise NotImplementedError("TODO (Preprocessing): Cài đặt hàm clean_and_scale_features().")


def sample_data(
    X_scaled: np.ndarray,
    df_meta: pd.DataFrame,
    n_samples: int = 300,
    random_state: int = 42,
) -> tuple[np.ndarray, pd.DataFrame]:
    """TODO: Lấy mẫu đại diện (ví dụ stratified theo `playlist_genre`) để chạy Hierarchical Clustering.

    Expected return
    ---------------
    X_sample : np.ndarray of shape (n_samples, n_features)
    df_meta_sample : pd.DataFrame of shape (n_samples, ...)
    """
    raise NotImplementedError("TODO (Sampling): Cài đặt hàm sample_data().")
