# Lanh / TV3 — Báo cáo & Bàn giao Giai đoạn 3 (Kiểm định LSH & Tinh chỉnh Văn bản trên Validation)

**Trạng thái:** Đã hoàn thành toàn bộ phần việc của **TV3 — Giai đoạn 3** trên dữ liệu thật `yelpzip` (`67,413` review) tuân thủ tuyệt đối giao thức chống rò rỉ thời gian của TV5 (**Train:** `47,249`, **Validation:** `10,058`, **Test:** `10,106` — **đóng băng hoàn toàn, không đụng tới**).

---

## 1. Đối chiếu yêu cầu & thành phần đã triển khai

| Yêu cầu TV3 (theo `chốt.md`) | Tình trạng | Mã nguồn & Đầu ra |
| :--- | :--- | :--- |
| MinHash + LSH + rescore chính xác (Jaccard / TF-IDF Cosine) & GCS nhân quả | **Hoàn thành & đã nối pipeline** | `src/text_pipeline/lsh_similarity.py`, đã nối chính thức vào `src/drm/stages/group_features.py`; xuất `reports/yelpzip_text_stage3/lsh_near_dup_pairs_train.csv` (**83 cặp gần trùng thật** trên Train kèm cả Jaccard & TF-IDF Cosine) |
| Kiểm định LSH so với Exact All-Pairs (đo Recall, tỷ lệ bỏ sót, Candidate FP, S-curve, Runtime & RAM) | **Hoàn thành** | `src/text_pipeline/lsh_audit.py` -> `reports/yelpzip_text_stage3/lsh_audit_primary.csv`, `lsh_audit_chronological.csv`, `lsh_scurve_primary.csv`, `lsh_scaling.csv` |
| Tinh chỉnh lựa chọn n-gram / biểu diễn văn bản tối ưu trên **Validation** (kèm kiểm chứng tích hợp vào B1) | **Hoàn thành** | `src/text_pipeline/text_tuning.py` -> `reports/yelpzip_text_stage3/text_tuning_val.csv`, `b1_text_integration_val.csv` |
| Script chạy một lệnh & kiểm thử chống rò rỉ | **Hoàn thành** | `configs/text_stage3.json`, `scripts/run_tv3_stage3.py`, `tests/test_text_stage3.py` (**22/22** unit test pass cùng Stage 1 & TV1 Stage 2) |

---

## 2. Giao thức chống rò rỉ dữ liệu (Strict Anti-Leakage)

Toàn bộ thực nghiệm Giai đoạn 3 tuân theo giao thức chia tập theo thời gian của TV5 (`temporal_train_val_test_split`, `70/15/15`, `snapshot_freq='W'`, `align_boundary=True`, đã qua `verify_no_leakage`):

* **Train:** `47,249` review (`2005-02-15` $\rightarrow$ `2013-10-06`) — dùng để lấy mẫu kiểm định LSH (không nhãn) và fit mọi bộ vector hóa `TfidfVectorizer`, `TruncatedSVD`, `StandardScaler`, mô hình `LogisticRegression`.
* **Validation:** `10,058` review (`2013-10-07` $\rightarrow$ `2014-06-01`) — dùng duy nhất để so sánh biểu diễn văn bản, tinh chỉnh siêu tham số và chọn ngưỡng `best_threshold`.
* **Test:** `10,106` review (`2014-06-02` $\rightarrow$ `2015-01-10`) — **bị hủy tham chiếu ngay sau bước chia tập**, tuyệt đối không transform hay chấm điểm trong Giai đoạn 3.
* **GCS chính thức (`compute_official_gcs_features`):** đã kiểm chứng tự động qua cả 3 lớp của TV1 (`check_feature_table`, `check_future_invariance`, `check_label_invariance`).

---

## 3. Phần A — Kiểm định LSH so với Exact All-Pairs

### 3.1. Thiết kế mẫu kiểm định (chỉ trên Train, không dùng nhãn)
Nếu lấy mẫu ngẫu nhiên đều $N = 3,000$ review trên 200 nhà hàng, xác suất cả hai review của một cặp gần trùng cùng rơi vào mẫu rất thấp ($\approx 0.4\%$). Do đó, kiểm định dùng hai lát cắt bổ trợ nhau trên **Train**:
1. **Mẫu chính (`product_cluster`, $N = 3,000$ review, $\binom{N}{2} = 4,498,500$ cặp):** gom trọn review của các nhà hàng lớn nhất trong Train để giữ nguyên các cặp gần trùng cùng sản phẩm.
2. **Mẫu đối chứng (`chronological_window`, $N = 2,500$ review, $\binom{N}{2} = 3,123,750$ cặp):** lấy 2,500 review liên tiếp cuối cùng của tập Train để kiểm tra độ ổn định trên cửa sổ thời gian thực tế.

Ground truth $E(\tau)$ được tính bằng **Exact All-Pairs** trên ma trận nhị phân shingle (`float64`, khớp tuyệt đối với công thức $|A \cap B| / |A \cup B|$). Sau khi LSH sinh tập ứng viên $C_{\text{LSH}}$, bước **Exact Rescoring** tính lại Jaccard chính xác nên **False Positive sau rescore luôn bằng 0 (`Precision = 100%`)**.

### 3.2. Kết quả Kiểm định LSH tại ngưỡng mục tiêu $\tau = 0.5$ (`N = 3,000`, `4,498,500` cặp)

| Cấu hình (`shingle`, `p`, `b`, `r`) | $\tau_{\text{inf}}$ lý thuyết | Exact Pairs ($\ge 0.5$) | LSH Candidates | TP sau rescore | Bỏ sót (FN) | **Recall** | **Miss Rate** | Candidate FP trước rescore | Giảm ứng viên | Exact (s) | LSH+Rescore (s) | Speedup | Peak RAM Exact / LSH (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`word3_p256_b64_r4`** | `0.3536` | 60 | 72 | 60 | 0 | **100.00%** | **0.00%** | 16.67% | 99.9984% | 0.68 | 1.44 | 0.47x | 101.5 / **6.7** |
| `word3_p128_b64_r2` | `0.1250` | 60 | 2,106 | 60 | 0 | **100.00%** | **0.00%** | 97.15% | 99.9532% | 0.68 | 1.33 | 0.51x | 101.5 / **3.4** |
| **`word3_p128_b32_r4` (đề xuất)** | `0.4204` | 60 | 68 | 59 | 1 | **98.33%** | **1.67%** | **13.24%** | **99.9985%** | 0.68 | 0.92 | 0.74x | 101.5 / **3.4** |
| `word2_p128_b32_r4` | `0.4204` | 64 | 101 | 63 | 1 | **98.44%** | **1.56%** | 37.62% | 99.9978% | 0.58 | 1.01 | 0.58x | 101.4 / **3.3** |
| `char_wb5_p128_b32_r4` | `0.4204` | 115 | 4,349 | 110 | 5 | **95.65%** | **4.35%** | **97.47%** | 99.9033% | **11.88** | **2.67** | **4.45x** | 186.8 / **4.2** |
| `word3_p64_b16_r4` | `0.5000` | 60 | 60 | 55 | 5 | 91.67% | 8.33% | 8.33% | 99.9987% | 0.68 | 0.66 | 1.03x | 101.5 / **1.7** |
| `word3_p256_b32_r8` | `0.6484` | 60 | 50 | 50 | 10 | 83.33% | 16.67% | 0.00% | 99.9989% | 0.68 | 1.15 | 0.59x | 101.5 / **6.7** |
| `word3_p128_b16_r8` | `0.7071` | 60 | 45 | 45 | 15 | 75.00% | 25.00% | 0.00% | 99.9990% | 0.68 | 0.73 | 0.93x | 101.5 / **3.4** |
| `char_wb5_p128_b16_r8` | `0.7071` | 115 | 73 | 72 | 43 | 62.61% | 37.39% | 1.37% | 99.9984% | **11.88** | **1.83** | **6.48x** | 186.8 / **4.2** |

* **Độ ổn định trên mẫu cửa sổ thời gian (`chronological_window`, $N = 2,500$):** `word3_p128_b32_r4` đạt **Recall = 100.0%** trên mọi ngưỡng $\tau \in [0.3, 0.7]$ (chỉ sinh đúng **6 ứng viên** trên `3,123,750` cặp, giảm **99.9998%**); trong khi `word3_p128_b16_r8` bị sót nặng (`Recall = 33.3%` tại $\tau = 0.5$).
* **Kiểm chứng đường cong S-curve (`lsh_scurve_primary.csv`):** Tỷ lệ bắt ứng viên thực nghiệm của tất cả các cấu hình bám sát công thức lý thuyết $P(s) = 1 - (1 - s^r)^b$ (ví dụ với `word3_p128_b32_r4`: bin `[0.1, 0.2)` bắt `0.0%` vs lý thuyết `1.6%`; `[0.5, 0.6)` bắt `91.7%` vs `95.4%`; $\ge 0.6$ bắt **`100.0%`** vs `99.8%–100.0%`).
* **Vai trò bắt buộc của Exact Rescoring:** Với `char_wb5_p128_b32_r4` hoặc `word3_p128_b64_r2`, tỷ lệ Candidate FP trước rescore lên tới **97.1%–97.5%**, nhưng bước rescore chính xác loại sạch **100% cặp nhiễu** (`fp_after_rescore = 0`, `precision_after_rescore = 1.0` trên toàn bộ 45/45 dòng kiểm định).

### 3.3. Đánh đổi khả năng mở rộng (Scaling: `word3_p128_b32_r4`, $\tau = 0.5$)

| Quy mô $N$ (review) | Tổng cặp $\binom{N}{2}$ | LSH Candidates | Giảm ứng viên | Cặp gần trùng ($\ge 0.5$) | LSH+Rescore (s) | Exact All-Pairs (s) | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 124,750 | 1 | 99.9992% | 0 | 0.13 | 0.11 | 0.88x |
| 1,000 | 499,500 | 1 | 99.9998% | 0 | 0.21 | 0.21 | 1.00x |
| 2,000 | 1,999,000 | 42 | 99.9979% | 37 | 0.38 | 0.41 | 1.07x |
| 3,000 | 4,498,500 | 68 | 99.9985% | 59 (exact 60) | 0.56 | 0.61 | 1.09x |
| 5,000 | 12,497,500 | 73 | 99.9994% | 60 | 1.02 | — *(không chạy $O(N^2)$)* | — |
| 10,000 | 49,995,000 | 83 | 99.9998% | 62 | 4.25 | — | — |
| 20,000 | 199,990,000 | 102 | 99.9999% | 66 | 15.61 | — | — |
| **47,249 (toàn bộ Train)** | **1,116,210,376** | **206** | **99.99998%** | **83** | **37.09** | **Bất khả thi về RAM/giờ** | — |

### 3.4. Danh sách cặp review gần trùng thực tế trên toàn bộ Train (`lsh_near_dup_pairs_train.csv`)
Chạy cấu hình đề xuất `word3_p128_b32_r4` ($\tau = 0.5$) kèm **Exact Rescoring cả Shingle Jaccard lẫn TF-IDF Cosine (fit trên Train)** trên toàn bộ `47,249` review Train (không đọc nhãn) mất **24.03 giây** (`0` bucket vượt trần `max_bucket_size=200`, `max_bucket_observed=7`):
* **Tổng ứng viên LSH:** `206` cặp $\rightarrow$ **xác nhận `83` cặp gần trùng thật** (trung bình `exact_jaccard = 0.8358`, `exact_tfidf_cosine = 0.9325`).
* **Phân loại hành vi:**
  * **`61` cặp cùng người dùng (`same_user = 1`)** đăng chéo giữa 2 nhà hàng (ví dụ: cùng một khách đăng nguyên bài so sánh *Pat's vs Geno's* cho cả hai địa điểm trong cùng ngày — hữu ích cho Error Analysis GĐ4 để tránh nhầm với cấu kết đa tài khoản).
  * **`22` cặp khác người dùng (`same_user = 0`)**, trong đó **`15` cặp khác người dùng trên cùng sản phẩm** (tín hiệu sao chép nội dung nghi vấn cấu kết rõ nét, ví dụ nhà hàng `375`, `2271`) và `7` cặp mẫu câu giống hệt nhau khác sản phẩm.

**Kết luận phần LSH:** Tại quy mô nhỏ ($N \le 3,000$, thưa như `word-3`), Exact dạng nhân ma trận thưa nhanh tương đương LSH nhưng đã tiêu tốn **30.2× RAM hơn** (`101.5 MB` vs `3.4 MB`; và với `char_wb-5` chậm hơn **4.45×**, tốn **45.0× RAM**). Khi lên toàn bộ Train (`47,249` review $\approx 1.12$ tỷ cặp), **chỉ LSH chạy khả thi (24–37 giây)**, nén $1.12$ tỷ cặp xuống còn đúng **206 ứng viên** và tìm ra **83 cặp gần trùng thật**. **Cấu hình LSH chốt cho GĐ4:** `word` 3-shingle, `min_shingles=3`, `num_perm=128`, `num_bands=32` ($r=4$, $\tau_{\text{inf}}=0.4204$) kèm **Exact Rescoring** (đạt **98.33% Recall tại $\tau=0.5$** và **100% tại $\tau \ge 0.6$**; nếu cần 100% Recall tại $\tau=0.4$ thì nâng lên `p=256, b=64, r=4`).

---

## 4. Phần B — Tinh chỉnh lựa chọn n-gram & biểu diễn văn bản trên Validation

### 4.1. So sánh 22 cấu hình biểu diễn văn bản đơn lẻ (Text-Only, Logistic Regression `class_weight="balanced"`, fit trên Train, chấm trên Validation)

Thước đo chính: **Average Precision (AP)** (tỷ lệ bị lọc cơ sở trên Validation $\approx 13.58\%$).

| Hạng | Cấu hình | Nhóm thí nghiệm | Chiều | **AP (Val)** | **AUC-ROC** | **F1@best** | **P@100** | **P@500** | **P@1000** | Vec+Train (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`word_1_2_20k_plus_surface_C0.25`** | Regularization + Surface | 20,019 | **0.2743** | **0.7093** | **0.3441** | **0.5100** | **0.3580** | **0.3190** | 22.6 |
| **2** | `hybrid_w12_c35_plus_surface_C0.25` | Hybrid + Surface + Reg | 40,019 | 0.2649 | 0.7019 | 0.3388 | 0.5000 | 0.3420 | 0.3190 | 111.5 |
| **3** | **`word_1_2_20k_svd64_plus_surface`** | Dense (cho cây/LightGBM) | **83** | **0.2649** | **0.7009** | **0.3386** | 0.4200 | 0.3520 | 0.3140 | 34.2 |
| 4 | `word_1_2_20k_C0.25` | Regularization (`C=0.25`) | 20,000 | 0.2593 | 0.7056 | 0.3431 | 0.4100 | 0.3300 | 0.3210 | 21.7 |
| 5 | `word_1_2_20k_plus_surface` | Surface (`C=1.0`) | 20,019 | 0.2543 | 0.6890 | 0.3284 | 0.4700 | 0.3400 | 0.2880 | 16.7 |
| 6 | `word_1_2_20k_svd32_plus_surface` | Dense SVD-32 | 51 | 0.2515 | 0.6924 | 0.3335 | 0.4200 | 0.3360 | 0.3000 | 12.5 |
| 7 | `word_1_2_20k_C0.5` | Regularization (`C=0.5`) | 20,000 | 0.2515 | 0.6962 | 0.3355 | 0.3900 | 0.3340 | 0.2940 | 17.2 |
| 8 | `word_1_2_20k_raw_text` | Preprocess (raw) | 20,000 | 0.2498 | 0.6893 | 0.3307 | 0.4400 | 0.3240 | 0.2850 | 34.9 |
| 9 | `word_1_2_50k` | Vocab 50k | 50,000 | 0.2459 | 0.6883 | 0.3271 | 0.3700 | 0.3180 | 0.2910 | 17.1 |
| 10 | `word_1_3_20k` | N-gram `(1, 3)` | 20,000 | 0.2447 | 0.6880 | 0.3233 | 0.3700 | 0.3300 | 0.2870 | 23.6 |
| 11 | `word_1_2_20k` *(mốc chuẩn GĐ1)* | N-gram `(1, 2)` | 20,000 | 0.2441 | 0.6847 | 0.3306 | 0.4200 | 0.3200 | 0.2710 | 10.5 |
| 12 | `word_1_2_20k_mindf2` | `min_df=2` | 20,000 | 0.2441 | 0.6848 | 0.3303 | 0.3900 | 0.3260 | 0.2670 | 10.5 |
| 13 | `word_1_2_500_b1default` *(mốc B1 TV5)* | Vocab 500 | 500 | 0.2416 | 0.6913 | 0.3290 | 0.3100 | 0.3140 | 0.2950 | 22.3 |
| 14 | `word_1_2_20k_drop_negation` | Ablation bỏ phủ định | 20,000 | 0.2411 | 0.6820 | 0.3282 | 0.4000 | 0.3240 | 0.2640 | 14.5 |
| 15 | `word_1_2_20k_mindf10` | `min_df=10` | 20,000 | 0.2411 | 0.6833 | 0.3276 | 0.3900 | 0.3200 | 0.2580 | 10.3 |
| 16 | `hybrid_w12_c35_20k20k` (`C=1.0`) | Hybrid không điều chuẩn | 40,000 | 0.2407 | 0.6797 | 0.3197 | 0.4000 | 0.3140 | 0.2770 | 69.3 |
| 17 | `word_1_2_20k_linear_tf` | `sublinear_tf=False` | 20,000 | 0.2404 | 0.6822 | 0.3252 | 0.3800 | 0.3080 | 0.2790 | 16.2 |
| 18 | `word_1_2_5k` | Vocab 5k | 5,000 | 0.2393 | 0.6832 | 0.3238 | 0.3100 | 0.3160 | 0.2730 | 13.4 |
| 19 | `char_wb_3_5_20k` | Char n-gram đơn lẻ | 20,000 | 0.2386 | 0.6791 | 0.3158 | 0.3600 | 0.3120 | 0.2890 | 37.2 |
| 20 | `word_1_1_20k` | Unigram `(1, 1)` | 16,623 | 0.2363 | 0.6796 | 0.3211 | 0.3500 | 0.3060 | 0.2900 | 4.6 |
| 21 | `word_1_2_20k_stopwords_keep_neg` | Bỏ stopword | 20,000 | 0.2260 | 0.6677 | 0.3166 | 0.3100 | 0.2800 | 0.2780 | 17.8 |
| 22 | `word_2_2_20k` | Chỉ Bigram `(2, 2)` | 20,000 | 0.2188 | 0.6629 | 0.3071 | 0.3000 | 0.2640 | 0.2550 | 7.5 |

**Các phát hiện chính từ tinh chỉnh trên Validation:**
1. **Bậc n-gram tối ưu là `word (1, 2)`:** Vượt rõ `unigram (1, 1)` (`+0.0079 AP`, `P@100: 0.42` vs `0.35`) và `bigram-only (2, 2)` (`+0.0253 AP`). Mở rộng lên `trigram (1, 3)` chỉ tăng `0.0005 AP` nhưng chậm gấp **2.3×** và giảm `P@100` (`0.37` vs `0.42`).
2. **Bảo toàn từ phủ định & không bỏ stopword:** Bỏ từ phủ định làm tụt cả AP (`0.2441 -> 0.2411`), AUC và F1; bỏ stopword làm tụt rất mạnh (`-0.0181 AP`, `P@100: 0.42 -> 0.31`) vì đại từ/từ chức năng là tín hiệu văn phong quan trọng trong review giả.
3. **Sức mạnh của lưu song song `text_raw` + `text_clean` (đặc trưng bề mặt):** Thêm 19 đặc trưng bề mặt & thống kê TF-IDF (chữ hoa, dấu `!`, độ dài, phủ định, entropy TF-IDF) vào `word (1, 2)` nâng AP từ `0.2441 -> 0.2543` (`C=1.0`) và lên **`0.2743`** (`C=0.25`, **`P@100 = 0.51`**, vượt `+20` điểm phần trăm so với mốc 500 từ `0.31`).
4. **Trọng số & điều chuẩn:** `sublinear_tf=True` tốt hơn linear TF (`0.2441` vs `0.2404`); `min_df=5` cân bằng nhất; điều chuẩn mạnh hơn (`C=0.25`) chống overfitting hiệu quả cho TF-IDF nhiều chiều (`+0.0152 AP` trên `word_1_2_20k`, `+0.0200 AP` khi ghép surface).

### 4.2. Kiểm chứng khi tích hợp vào B1 nhân quả của TV5 (Validation)

Ghép biểu diễn văn bản vào đúng 34 đặc trưng phi văn bản nhân quả của `B1FeatureExtractor` (B0 + hành vi User + sản phẩm + thời gian, chỉ fit trên Train):

| Mô hình tích hợp B1 (Logistic Regression) | Tổng số chiều | **AP (Val)** | **AUC-ROC** | **F1@best** | **P@100** | **P@500** | **P@1000** | Vec+Train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1 + hybrid_w12_c35_plus_surface_C0.25` | 40,053 | **0.3179** | 0.7634 | 0.3893 | **0.5400** | 0.4100 | **0.3750** | 159.0 |
| **`B1 + word_1_2_20k_plus_surface_C0.25` (chốt cho LR)** | 20,053 | **0.3173** | **0.7658** | **0.3926** | 0.5100 | **0.4220** | 0.3630 | **44.2** |
| **`B1 + word_1_2_20k_svd64_plus_surface` (chốt cho LightGBM)** | **117** | **0.3147** | **0.7647** | **0.3927** | 0.4800 | 0.4140 | 0.3560 | **41.2** *(train 3.0s)* |
| `B1 + word_1_2_20k_C0.25` | 20,034 | 0.3086 | 0.7628 | 0.3886 | 0.5000 | 0.4160 | 0.3510 | 34.5 |
| `B1 + word_1_2_500_b1default` *(mốc B1 TV5 hiện tại)* | 534 | 0.3037 | 0.7593 | 0.3818 | 0.4700 | 0.3860 | 0.3630 | 10.7 |
| `B1 + word_1_1_20k` (`C=1.0`) | 16,657 | 0.2997 | 0.7520 | 0.3818 | 0.4800 | 0.3980 | 0.3460 | 20.3 |
| `B1 + word_1_2_20k` (`C=1.0`, chưa điều chuẩn) | 20,034 | 0.2989 | 0.7511 | 0.3764 | 0.4900 | 0.3820 | 0.3510 | 44.3 |
| `B1_nontext_only` *(đối chứng không văn bản)* | 34 | 0.2610 | 0.7333 | 0.3550 | 0.2900 | 0.3220 | 0.3180 | 0.0 |

**Khuyến nghị cấu hình văn bản chốt cho Giai đoạn 4 (đóng băng từ Validation):**
* **Cho mô hình tuyến tính (`LogisticRegression`):** `text_clean` (bảo toàn phủ định, không bỏ stopword) + `TF-IDF word (1, 2)`, `max_features=20,000`, `min_df=5`, `sublinear_tf=True` + **19 đặc trưng bề mặt/TF-IDF** + điều chuẩn `C=0.25`. Đạt **`AP = 0.3173`, `AUC = 0.7658`, `P@500 = 0.422`** (tăng `+0.0137 AP` so với B1 mặc định `500` từ, `+0.0563 AP` so với phi văn bản, và nhanh gấp **3.6×** so với hybrid `40k` trong khi AUC/F1/P@500 đều nhỉnh hơn).
* **Cho mô hình cây (`LightGBM` / bảng gọn):** `word (1, 2) 20k -> TruncatedSVD(64)` (fit chỉ trên Train) + **19 đặc trưng bề mặt/TF-IDF** (tổng chỉ **83 cột văn bản**, `117` cột B1). Đạt **`AP = 0.3147`, `AUC = 0.7647`, `F1 = 0.3927`**, vượt mốc B1 500 từ (`0.3037`) với **số chiều nhỏ hơn 4.6×** và thời gian huấn luyện chỉ `3.0s`.

---

## 5. Giới hạn & lưu ý (Limitations)

1. **Đánh giá tích hợp B1 trên môi trường hiện tại** chạy với backbone `LogisticRegression` (`lightgbm` chưa cài trên Python 3.14 cục bộ); khi TV1/TV5 đóng băng GĐ4 có cài `LightGBM`, cấu hình gọn `svd64_plus_surface` (83 chiều) đã sẵn sàng để kiểm chứng trực tiếp.
2. **Độ nhạy LSH với câu quá ngắn:** Các review có `< 3` word 3-shingles (`< 5` từ sạch) được loại khỏi LSH để tránh bùng nổ bucket giả; các cụm trùng ngắn cực đoan (`love it`, `yum`) đã được xử lý riêng ở tầng trùng khớp chính xác / bề mặt.
3. **Nhãn YelpZip là nhãn bộ lọc gần đúng (proxy label):** Kết quả tinh chỉnh tối ưu hóa khả năng dự đoán quyết định lọc của hệ thống, không đồng nghĩa 100% nhãn gian lận xác minh thủ công.

---

## 6. Lệnh tái lập & kiểm thử

```bash
# Kiểm thử đơn vị + chống rò rỉ TV3 (Stage 1 + Stage 3)
python -m pytest tests/test_text_stage1.py tests/test_text_stage3.py -v

# Chạy lại toàn bộ thực nghiệm Giai đoạn 3 trên yelpzip (Train/Val only, không chạm Test)
python scripts/run_tv3_stage3.py --config configs/text_stage3.json
```
