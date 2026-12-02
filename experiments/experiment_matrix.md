# Ma Trận Thực Nghiệm — Phân Cụm Nhạc Spotify Theo Mood/Vibe

## 1. Dữ liệu & Tiền xử lý
- **Dataset gốc:** `spotify_songs.csv` (32,833 dòng).
- **Tập mẫu thực nghiệm:** Lấy mẫu phân tầng (Stratified Sampling) theo `playlist_genre` với $N = 5,000$ bài hát (`random_state=42`) để đảm bảo tính khả thi về bộ nhớ $O(N^2)$ cho Hierarchical Clustering.
- **Đặc trưng sử dụng (11 Audio Features):** `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `key`, `mode`.
- **Chuẩn hóa:** Z-score (`StandardScaler`) đưa toàn bộ 11 đặc trưng về trung bình $\mu = 0$, độ lệch chuẩn $\sigma = 1$.

## 2. Thiết kế Ma trận Thực nghiệm (35 cấu hình)
Số cụm khảo sát $K \in \{4, 5, 6\}$ dựa trên **Mô hình cảm xúc 2 chiều của Russell (Valence × Energy)** mở rộng. Lưu ý: `ward` linkage chỉ áp dụng với `euclidean` do ràng buộc tối thiểu hóa phương sai nội cụm.

| Nhóm mô hình | Thuật toán | Linkage | Distance Metric | Tham số thử nghiệm | Số cấu hình |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mô hình chính** | Hierarchical (HCA) | `ward` | `euclidean` | $K \in \{4, 5, 6\}$ | 3 |
| **Mô hình chính** | Hierarchical (HCA) | `complete` | `euclidean`, `manhattan`, `cosine` | $K \in \{4, 5, 6\}$ | 9 |
| **Mô hình chính** | Hierarchical (HCA) | `average` | `euclidean`, `manhattan`, `cosine` | $K \in \{4, 5, 6\}$ | 9 |
| **Mô hình chính** | Hierarchical (HCA) | `single` | `euclidean`, `cosine` | $K \in \{4, 5, 6\}$ | 6 |
| **Đối chứng 1** | K-Means | — | `euclidean` | $K \in \{4, 5, 6\}$, `n_init=10` | 3 |
| **Đối chứng 2** | DBSCAN | — | `euclidean` | `eps` $\in \{1.0, 1.2, 1.4\}$, `min_samples=15` | 3 |
| **Đối chứng 2** | DBSCAN | — | `cosine` | `eps` $\in \{0.07, 0.09\}$, `min_samples=15` | 2 |

## 3. Tiêu chí Đánh giá
1. **Silhouette Score** ($\in [-1, 1]$, càng cao càng tốt): Đo độ gắn kết nội cụm so với cụm lân cận gần nhất.
2. **Davies-Bouldin Index (DBI)** ($\ge 0$, càng thấp càng tốt): Đo tỷ lệ phân tán nội cụm trên khoảng cách giữa các tâm cụm.
3. **Calinski-Harabasz Index (CHI)** ($> 0$, càng cao càng tốt): Đo tỷ lệ phương sai liên cụm trên phương sai nội cụm.
4. **Runtime (giây)** & **Phân bổ kích thước cụm (`cluster_sizes`, `size_std`)**: Phát hiện hiện tượng *chaining effect* (một cụm ôm $>95\%$ dữ liệu) và đánh giá chi phí tính toán.