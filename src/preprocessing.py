"""Preprocessing, feature selection, and harmony encoding utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


# 6 audio features cốt lõi (bản nhóm đề xuất)
MOOD_FEATURES_6: list[str] = [
    "danceability",
    "energy",
    "loudness",
    "acousticness",
    "valence",
    "tempo",
]

# 4 audio features tối ưu nhất theo thực nghiệm (loại loudness trùng energy & tempo nhiễu)
MOOD_FEATURES_4: list[str] = [
    "danceability",
    "energy",
    "acousticness",
    "valence",
]

# Alias mặc định
MOOD_FEATURES: list[str] = list(MOOD_FEATURES_6)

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


def encode_mode_weighted(mode_values: np.ndarray | pd.Series, weight: float = 0.30) -> np.ndarray:
    """Chuyển `mode` (dù gốc 0/1 hay đã Z-score) về {-weight, +weight} để tránh xé đôi cụm."""
    arr = np.asarray(mode_values, dtype=float)
    # Nếu là 0/1 gốc thì > 0.5 là Major (1); nếu đã Z-score thì > 0 là Major (1)
    is_major = arr > (0.5 if arr.min() >= 0.0 else 0.0)
    mode_centered = np.where(is_major, 1.0, -1.0)
    return (weight * mode_centered).reshape(-1, 1)


def encode_key_circle_of_fifths(key_values: np.ndarray | pd.Series, weight: float = 0.15) -> np.ndarray:
    """Mã hóa `key` (0..11) sang tọa độ vòng tròn theo Circle of Fifths (sin, cos) có trọng số.

    Nhờ sắp xếp theo vòng quãng 5 (`(key * 7) % 12`), các giọng gần nhau về hòa âm
    (ví dụ C và G) sẽ có khoảng cách hình học nhỏ nhất trên đường tròn đơn vị.
    """
    arr = np.asarray(key_values, dtype=float)
    # Khôi phục chính xác chỉ số nguyên 0..11 nếu cột `key` đã được Z-score sẵn
    if arr.min() < 0.0 or arr.max() <= 5.0:
        key_int = np.round((arr - arr.min()) / (arr.max() - arr.min()) * 11.0)
    else:
        key_int = np.round(arr)

    cof_pos = (key_int * 7.0) % 12.0
    angles = 2.0 * np.pi * cof_pos / 12.0
    return np.column_stack([weight * np.sin(angles), weight * np.cos(angles)])


def build_mood_feature_matrix(
    df: pd.DataFrame,
    base_features: Sequence[str] = MOOD_FEATURES_4,
    use_mode: bool = False,
    use_key_cof: bool = False,
    mode_weight: float = 0.30,
    key_weight: float = 0.15,
) -> tuple[np.ndarray, list[str]]:
    """Tạo ma trận đặc trưng Mood từ DataFrame đã chuẩn hóa Z-score (tùy chọn gắn key, mode)."""
    parts: list[np.ndarray] = [df[list(base_features)].to_numpy(dtype=float)]
    names: list[str] = list(base_features)

    if use_mode:
        parts.append(encode_mode_weighted(df["mode"], weight=mode_weight))
        names.append(f"mode_w{mode_weight}")

    if use_key_cof:
        parts.append(encode_key_circle_of_fifths(df["key"], weight=key_weight))
        names.extend([f"key_cof_sin_w{key_weight}", f"key_cof_cos_w{key_weight}"])

    return np.hstack(parts), names
