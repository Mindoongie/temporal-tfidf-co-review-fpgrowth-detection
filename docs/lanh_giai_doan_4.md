# Lanh (TV3) · Báo cáo Giai đoạn 4 — Khai phá Văn bản, LSH & Error Analysis trên tập Test cuối

> **Phạm vi bàn giao GĐ4 (theo `chốt.md`):**
> 1. Phần báo cáo hoàn chỉnh mảng **Khai phá văn bản & LSH** (từ tiền xử lý giữ phủ định, TF-IDF, MinHash/LSH + rescore chính xác, GCS nhân quả đến **bảng đánh đổi Recall/Runtime/RAM** và tinh chỉnh Validation).
> 2. **Error Analysis phần nội dung trên tập Test cuối (`10,106` review, `2014-06-02` $\rightarrow$ `2015-01-10`)** chạy **1 lần duy nhất** trên cấu hình đóng băng từ Giai đoạn 3 (ngưỡng phân loại khóa cứng trên Validation, tuyệt đối không tinh chỉnh lại trên Test).
> 3. Script [run_tv3_stage4.py](../scripts/run_tv3_stage4.py) hỗ trợ cắm trực tiếp file dự đoán Test B3 chính thức của TV1 qua cờ `--external-predictions` khi TV1 công bố bản chạy Test tổng hợp.

---

## 1. Kiến trúc Khai phá Văn bản & Chống rò rỉ (GĐ1 → GĐ3)

Toàn bộ pipeline văn bản của TV3 ([`src/text_pipeline/`](../src/text_pipeline/)) vận hành trên bộ dữ liệu chốt `yelpzip` (**67,413** review, **32,845** user, **200** nhà hàng; tỷ lệ bị lọc **15.29%**), chia theo ranh giới tuần của TV5 (`temporal_train_val_test_split`, `seed=42`, `snapshot_freq='W'`):
- **Train:** `47,249` review (`2005-02-15` $\rightarrow$ `2013-10-06`) — duy nhất dùng để chạy EDA, fit `TfidfVectorizer`, `TruncatedSVD`, `StandardScaler` và huấn luyện mô hình.
- **Validation:** `10,058` review (`2013-10-07` $\rightarrow$ `2014-06-01`) — duy nhất dùng để so sánh biểu diễn văn bản và chốt ngưỡng vận hành `best_threshold`.
- **Test cuối:** `10,106` review (`2014-06-02` $\rightarrow$ `2015-01-10`, tỷ lệ bị lọc **16.58%** = `1,676` review) — chỉ mở khóa chấm **1 lần duy nhất** với ngưỡng đóng băng từ Validation (`tune_threshold=False`).

### 1.1. Lưu song song `text_raw` / `text_clean` & bảo toàn từ phủ định
- **`text_raw`** giữ nguyên chữ hoa/thường, dấu câu (`!`, `?`), HTML/URL gốc để tính 14 đặc trưng bề mặt và đối chiếu Error Analysis.
- **`text_clean`** ([`preprocess.py`](../src/text_pipeline/preprocess.py)): giải mã HTML, bỏ URL, mở rộng viết tắt phủ định trước khi bỏ dấu câu (`won't -> will not`, `didn't -> did not`, `can't -> cannot`), chuyển chữ thường và **bảo toàn 13 từ phủ định** (`no`, `not`, `never`, `without`, ...).
- **Lý do thực nghiệm từ EDA Train (`47,249` review):** **70.20%** review chứa ít nhất một từ phủ định (`not` đứng hạng 11 toàn từ điển, bigram `do not` đứng hạng 13); trùng khớp chính xác chỉ chiếm `0.174%` (`text_raw`) / `0.320%` (`text_clean`) và đa số là câu siêu ngắn (`love it`, `the best`) $\rightarrow$ khẳng định phải dùng **MinHash + LSH** cho gần trùng dài hơn.

### 1.2. MinHash + Banded LSH, Rescore chính xác & GCS nhân quả
- **MinHash + LSH + Exact Rescoring ([`lsh_similarity.py`](../src/text_pipeline/lsh_similarity.py)):** triển khai thuần NumPy (hàm băm phổ quát trên số nguyên tố Mersenne $2^{31}-1$, tất định 100% theo `seed=42`, chặn bucket quá cỡ `max_bucket_size=200`). Mọi cặp ứng viên LSH đều được **rescore chính xác** cả **Shingle Jaccard** lẫn **TF-IDF Cosine** nên **False Positive sau rescore luôn bằng 0 (`Precision = 100%`)**.
- **GCS chính thức (`compute_official_gcs_features`):** đã nối vào pipeline chung [`src/drm/stages/group_features.py`](../src/drm/stages/group_features.py) (xuất 7 cột `gcs_*`: `gcs_has_group`, `gcs_max/mean_group_sim`, `gcs_max/mean_sim_to_members`, `gcs_max_jaccard_to_members`, `gcs_n_member_reviews`), chỉ so sánh giữa **các thành viên khác nhau** trên cùng sản phẩm hỗ trợ với `timestamp <= T_k`, đã vượt qua 3 lớp `leakcheck` của TV1 và bài kiểm tra bất biến tương lai tại 6 mốc của TV1 (`reports/tv1_stage3_protocol_audit.md`: lệch 0/421,776 review).
- **Đóng góp GCS trong Ablation của TV4 (`reports/hien_stage3/ablation.csv`):** thêm riêng khối `gcs_*` vào nền B1 (`only_text`) giữ nguyên/tăng nhẹ AP (`0.34158 -> 0.34160`, `AUC: 0.77107 -> 0.77147`); bỏ `gcs_*` khỏi B3 đầy đủ (`without_text`) làm AP giảm từ `0.33570 -> 0.33366` (`ΔAP = -0.00204`). Tuy nhiên, do độ phủ nhóm FP-Growth trên YelpZip chỉ khoảng `1.03%` review Validation (báo cáo TV2), sức mạnh lớn nhất của trụ cột văn bản nằm ở tầng **nội dung + bề mặt cá nhân (B1)** và **phát hiện cụm copy-paste xuyên tài khoản bằng LSH**.

---

## 2. Bảng đánh đổi LSH: Recall / Candidate FP / Runtime / RAM

Kiểm định trên mẫu chỉ thuộc Train (`product_cluster`, $N = 3{,}000$ review, $\binom{N}{2} = 4{,}498{,}500$ cặp) đối chiếu với **Exact All-Pairs (`float64`)** tại ngưỡng mục tiêu $\tau = 0.5$ ([`lsh_audit_primary.csv`](../reports/yelpzip_text_stage3/lsh_audit_primary.csv)):

| Cấu hình (`shingle`, `p`, `b`, `r`) | $\tau_{\text{inf}}$ | Exact ($\ge 0.5$) | LSH Cands | TP | Bỏ sót (FN) | **Recall** | **Miss Rate** | Cand FP trước rescore | FP sau rescore | Exact (s) | LSH+Rescore (s) | Speedup | Peak RAM Exact / LSH (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `word3_p256_b64_r4` | 0.354 | 60 | 72 | 60 | 0 | **100.00%** | 0.00% | 16.67% | **0** | 0.68 | 1.44 | 0.47x | 101.5 / **6.7** |
| `word3_p128_b64_r2` | 0.125 | 60 | 2,106 | 60 | 0 | **100.00%** | 0.00% | 97.15% | **0** | 0.68 | 1.33 | 0.51x | 101.5 / **3.4** |
| **`word3_p128_b32_r4` (chốt)** | **0.420** | **60** | **68** | **59** | **1** | **98.33%** | **1.67%** | **13.24%** | **0** | **0.68** | **0.92** | **0.74x** | **101.5 / 3.4** |
| `word2_p128_b32_r4` | 0.420 | 64 | 101 | 63 | 1 | 98.44% | 1.56% | 37.62% | **0** | 0.58 | 1.01 | 0.58x | 101.4 / **3.3** |
| `char_wb5_p128_b32_r4` | 0.420 | 115 | 4,349 | 110 | 5 | 95.65% | 4.35% | 97.47% | **0** | **11.88** | **2.67** | **4.45x** | 186.8 / **4.2** |
| `word3_p64_b16_r4` | 0.500 | 60 | 60 | 55 | 5 | 91.67% | 8.33% | 8.33% | **0** | 0.68 | 0.66 | 1.03x | 101.5 / **1.7** |
| `word3_p256_b32_r8` | 0.648 | 60 | 50 | 50 | 10 | 83.33% | 16.67% | 0.00% | **0** | 0.68 | 1.15 | 0.59x | 101.5 / **6.7** |
| `word3_p128_b16_r8` | 0.707 | 60 | 45 | 45 | 15 | 75.00% | 25.00% | 0.00% | **0** | 0.68 | 0.73 | 0.93x | 101.5 / **3.4** |
| `char_wb5_p128_b16_r8` | 0.707 | 115 | 73 | 72 | 43 | 62.61% | 37.39% | 1.37% | **0** | **11.88** | **1.83** | **6.48x** | 186.8 / **4.2** |

![Đánh đổi Recall/Runtime và đường cong S-curve LSH](../reports/yelpzip_text_stage4/lsh_recall_runtime_tradeoff.png)

**Khả năng mở rộng của cấu hình chốt `word3_p128_b32_r4` (`lsh_scaling.csv` & toàn bộ 67,413 review):**
- Trên mẫu nhỏ $N = 3{,}000$, LSH tiết kiệm **30.2× RAM** (`3.4 MB` vs `101.5 MB`) với `word-3`, và nhanh hơn **4.45×**, nhẹ RAM hơn **45.0×** với `char_wb-5`.
- Trên toàn bộ Train (**47,249** review $\approx 1.12$ tỷ cặp): chạy trong **24.0–37.1 giây**, nén xuống còn **206 ứng viên** (giảm **99.99998%**), xác nhận **83 cặp gần trùng thật** (gồm `61` cặp cùng user đăng chéo 2 quán và `22` cặp khác user, trong đó `15` cặp khác user cùng nhà hàng).
- Trên toàn bộ `yelpzip` (**67,413** review $\approx 2.27$ tỷ cặp): chạy xong trong **60.17 giây**, chỉ còn **1,003 ứng viên** và xác nhận **714 cặp gần trùng thật** (`0` bucket vượt trần `200`). Đáng chú ý, **564/714 cặp có liên quan đến tập Test cuối** (giai đoạn cuối 2014–đầu 2015 xuất hiện nhiều cụm copy-paste đa tài khoản rõ rệt).

---

## 3. Tinh chỉnh biểu diễn văn bản trên Validation (khóa trước khi mở Test)

![So sánh AP Validation của các biểu diễn văn bản](../reports/yelpzip_text_stage4/text_tuning_val_comparison.png)

Từ 22 cấu hình Text-Only (`text_tuning_val.csv`) và 8 cấu hình tích hợp B1 (`b1_text_integration_val.csv`) trên Validation:
1. **`word (1, 2)` tối ưu** hơn `(1, 1)`, `(2, 2)` và gọn hơn `(1, 3)` gấp 2.3×.
2. **Bảo toàn từ phủ định và giữ stopword** đều nâng AP (`bỏ stopword` làm tụt mạnh `-0.0181 AP`; `bỏ phủ định` giảm `-0.0030 AP`).
3. **19 đặc trưng bề mặt (`text_raw` + thống kê TF-IDF) + điều chuẩn `C = 0.25`** tạo bước nhảy lớn nhất: nâng `Text-Only` lên `AP = 0.2743` (`P@100 = 0.51`) và nâng `B1 + Text` lên **`AP = 0.3173`, `AUC = 0.7658`, `P@500 = 0.422`** (vượt `+0.0137 AP` so với B1 500 từ mặc định và `+0.0563 AP` so với B1 phi văn bản). Bản gọn cho LightGBM (`SVD-64 + 19 surface`, 83 chiều) đạt `AP = 0.3147`, `F1 = 0.3927`.

*(Ghi chú kỹ thuật GĐ4: trong quá trình kiểm tra chi tiết Error Analysis, phát hiện nhánh ASCII của `extract_surface_features` trong `preprocess.py` tính ngược phần bù cho `text_uppercase_ratio` và `text_digit_ratio`. Sau khi vá công thức về đúng miền `[0, 1]`, cấu hình đóng băng được chấm nhất quán trên Validation để chốt lại ngưỡng vận hành trước khi mở Test 1 lần duy nhất).*

---

## 4. Kết quả chấm 1 lần duy nhất trên Tập Test cuối (`10,106` review)

Toàn bộ mô hình fit trên Train (`47,249`), khóa cứng ngưỡng trên Validation (`10,058`), áp dụng **1 lần duy nhất** lên Test (`10,106`, tỷ lệ bị lọc cơ sở **16.58%**, `tune_threshold=False`, [`test_metrics_frozen.csv`](../reports/yelpzip_text_stage4/test_metrics_frozen.csv)):

| Mô hình (đóng băng GĐ3, LR `C=0.25`) | Tập đánh giá | Ngưỡng khóa (Val) | **AP** | **AUC-ROC** | **F1** | **Precision** | **Recall** | **P@100** | **P@500** | **P@1000** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TextOnly_word_1_2_20k_plus_surface` | Validation (tham chiếu) | `0.5449` | 0.2682 | 0.7071 | 0.3417 | 0.2393 | 0.5974 | 0.4600 | 0.3680 | 0.3250 |
| **`TextOnly_word_1_2_20k_plus_surface`** | **Test cuối (1 lần)** | **`0.5449`** | **0.2988** | **0.6902** | **0.3626** | **0.2652** | **0.5734** | **0.4300** | **0.3840** | **0.3760** |
| `B1 + word_1_2_20k_plus_surface` | Validation (tham chiếu) | `0.6143` | 0.3152 | 0.7644 | 0.3901 | 0.2771 | 0.6589 | 0.5000 | 0.4240 | 0.3610 |
| **`B1 + word_1_2_20k_plus_surface`** | **Test cuối (1 lần)** | **`0.6143`** | **0.4162** | **0.7765** | **0.4316** | **0.3164** | **0.6784** | **0.6200** | **0.5800** | **0.5040** |

**Nhận xét khái quát hóa trên Test:** Không có hiện tượng sụt giảm/overfitting khi chuyển từ Validation sang Test; ngược lại `B1 + Text` đạt **`AP = 0.4162` (+0.1174 so với Text-Only)**, **`AUC = 0.7765`**, và **`Precision@100 = 62.0%`**, **`Precision@500 = 58.0%`** (gấp **3.5–3.7×** tỷ lệ cơ sở 16.58% của tập Test). Ma trận nhầm lẫn trên `10,106` review Test:
- **`Text-Only`:** `TP = 961`, `FN = 715`, `FP = 2,663`, `TN = 5,767`.
- **`B1 + Text`:** `TP = 1,137`, `FN = 539`, `FP = 2,456`, `TN = 5,974`.

---

## 5. Error Analysis phần nội dung trên Tập Test cuối

### 5.1. Hồ sơ ngôn ngữ & độ tương đồng của 4 nhóm kết quả (`B1 + Text`, Test)

| Nhóm | Số review | Tỷ lệ Test | $\bar{p}$ | Trung vị từ | `< 15` từ | Có phủ định | `max_cos` khác user (TB) | `cos >= 0.35` | Trùng LSH ($\ge 0.5$) | Sao cực đoan `{1, 5}` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP** *(bắt đúng review lọc)* | 1,137 | 11.25% | 0.783 | **38** | **19.6%** | 45.8% | **0.273** | **18.7%** | 5.7% | **65.2%** |
| **FN** *(bỏ sót review lọc)* | **539** | 5.33% | 0.467 | **63** | 6.1% | **61.8%** | 0.250 | 10.4% | **8.2%** | 39.9% |
| **FP** *(báo nhầm review thật)* | **2,456** | 24.30% | 0.727 | **43** | **10.2%** | 50.2% | 0.205 | **6.6%** | 1.3% | **65.1%** |
| **TN** *(đúng review thật)* | 5,974 | 59.11% | 0.310 | **87** | 2.0% | **68.7%** | 0.188 | 2.8% | 1.1% | 38.4% |

![Phân bố lỗi nội dung và hiệu năng theo độ dài review trên Test](../reports/yelpzip_text_stage4/error_analysis_test.png)

### 5.2. Phân loại nguyên nhân lỗi False Negative & False Positive

Từ [`error_taxonomy_text_only.csv`](../reports/yelpzip_text_stage4/error_taxonomy_text_only.csv) và [`error_taxonomy_b1_text.csv`](../reports/yelpzip_text_stage4/error_taxonomy_b1_text.csv) (các hạng mục có thể giao nhau một phần trên cùng một review):

| Loại lỗi | Nhóm nguyên nhân nội dung | `Text-Only` (số lượng / %) | `B1 + Text` (số lượng / %) | Trung vị số từ (`B1+Text`) | Giải thích cơ chế lỗi |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **FN** | **Review bị lọc nhưng KHÔNG copy từ ngữ** *(không trùng LSH & `max_cos < 0.35`)* | **618 / 86.4%** | **480 / 89.1%** | 68 từ | **Nguyên nhân FN lớn nhất:** đa số review bị lọc được viết độc lập, câu chữ tự nhiên, không sao chép mẫu nên tín hiệu trùng lặp không kích hoạt. |
| **FN** | **Review bị lọc ngụy trang giọng tự nhiên / có từ phủ định** | 447 / 62.5% | 333 / 61.8% | 95 từ | Chứa từ phủ định và mô tả cân bằng (điểm 4 sao chiếm đa số, chỉ 39.9% cực đoan), rất gần phân bố của `TN` (68.7% phủ định). |
| **FN** | **Review bị lọc viết dài tự nhiên (`>= 100` từ)** | 220 / 30.8% | 175 / 32.5% | 151 từ | Mô hình học xu hướng review dài thường là thật (`TN` trung vị 87 từ vs `TP` 38 từ) nên kéo xác suất của review bị lọc dài xuống thấp. |
| **FN** | **Câu quá ngắn (`< 15` từ / `< 25` từ)** | 32 (4.5%) / 89 (12.4%) | 33 (6.1%) / 69 (12.8%) | 6 / 15 từ | Thiếu hẳn ngữ cảnh từ vựng: gồm cả review chỉ chứa dấu câu (`":"`, `".."`, 0 từ sạch) và **spam tiếng nước ngoài (tiếng Nhật)** bị bước chuẩn hóa ASCII lọc sạch từ khóa. |
| **FN** | **Review bị lọc CÓ copy/trùng LSH hoặc `cos >= 0.35` nhưng vẫn sót** | **97 / 13.6%** | **59 / 11.0%** | 34 từ | **Bằng chứng đắt giá cho LSH:** `B1+Text` chỉ đọc nội dung đơn lẻ nên bỏ sót **44 review bị lọc có bản sao LSH giống hệt (`Jaccard = 1.0`)** viết bằng tiếng Anh tự nhiên! |
| **FP** | **Review hợp lệ ngắn hoặc cảm thán mạnh** *(`< 25` từ hoặc `>= 3` dấu `!` hoặc chữ hoa `>= 15%`)* | **1,060 / 39.8%** | **909 / 37.0%** | 20 từ | Khách thật viết khen ngắn gọn, nhiều dấu `!` hoặc viết hoa nhấn mạnh bị mô hình nhầm với phong cách spam. |
| **FP** | **Review hợp lệ dùng mẫu câu phổ biến / tương đồng cao** *(trùng LSH hoặc `cos >= 0.35` hoặc `>= 2` cụm khen mẫu)* | **293 / 11.0%** | **282 / 11.5%** | 29 từ | Khách thật dùng các khuôn mẫu khen quen thuộc (*"love this place!"*, *"Always the best."*, mô tả *Reading Terminal Market* trùng từ khóa địa danh). |
| **FP** | **Review hợp lệ siêu ngắn (`< 15` từ)** | 300 / 11.3% | 251 / 10.2% | 8 từ | Nhóm `< 15` từ có tỷ lệ bị lọc thật rất cao (`41.0%`), khiến mô hình đánh cờ mạnh tay và đẩy **FPR nhóm này lên tới 68.2% (`B1+Text`) / 81.5% (`Text-Only`)**. |
| **FP** | **Hiệu ứng cộng hưởng Cold-start (`user_is_singleton = 1`)** | 1,487 / 55.8% | **1,941 / 79.0%** | 47 từ | Khi ghép vào `B1`, tài khoản chỉ có 1 review kèm đánh giá 5 sao ngắn tạo thiên kiến mạnh, đẩy gần 4/5 số ca báo nhầm rơi vào nhóm người dùng mới. |

### 5.3. Hiệu năng theo lát cắt độ dài, phủ định và độ tương đồng (`B1 + Text`, Test)

| Chiều phân tách | Lát cắt | Số review | Tỷ lệ bị lọc | **AP** | **AUC** | **Precision** | **Recall** | **FPR** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Độ dài** | `< 15` từ | 624 | **41.03%** | **0.6435** | 0.7175 | 0.4705 | **0.8711** | **0.6821** |
| **Độ dài** | `15–49` từ | 3,125 | 20.54% | 0.4046 | 0.7122 | 0.2956 | 0.7321 | 0.4511 |
| **Độ dài** | `50–149` từ | 4,391 | 13.71% | 0.3484 | 0.7650 | 0.2911 | 0.5914 | 0.2288 |
| **Độ dài** | `150+` từ | 1,966 | **8.95%** | 0.3440 | **0.8344** | 0.2876 | **0.5000** | **0.1218** |
| **Phủ định** | Không phủ định | 3,917 | 20.99% | 0.4795 | 0.7608 | 0.3351 | 0.7494 | 0.3948 |
| **Phủ định** | Có phủ định | 6,189 | 13.80% | 0.3617 | 0.7806 | 0.2969 | 0.6101 | 0.2313 |
| **Tương đồng** | `cos < 0.20` (độc nhất) | 6,707 | 13.52% | 0.3447 | 0.7720 | 0.2682 | 0.6351 | 0.2710 |
| **Tương đồng** | `0.20 <= cos < 0.35` | 2,802 | 17.88% | 0.4366 | 0.7665 | 0.3259 | 0.6966 | 0.3138 |
| **Tương đồng** | `cos >= 0.35` (tương đồng cao) | 597 | **44.89%** | **0.6812** | 0.7212 | **0.5668** | **0.7910** | 0.4924 |

**Quy luật quan trọng rút ra:**
1. **Đánh đổi độ dài – thiên kiến chiều dài:** Review ngắn (`< 15` từ) có tỷ lệ bị lọc cao gấp **4.6×** review dài (`41.0%` vs `8.95%`), giúp Recall đạt `87.1%` nhưng làm **FPR phình lên 68.2%**. Ngược lại, ở nhóm `150+` từ, mô hình xếp hạng nội bộ rất tốt (`AUC = 0.8344`) nhưng với một ngưỡng cố định chung thì **Recall tụt xuống chỉ còn 50.0%**.
2. **Giá trị thực chứng của tín hiệu tương đồng:** Tỷ lệ bị lọc thực tế trên Test tăng vọt từ **13.52%** (nhóm độc nhất `cos < 0.20`) lên **44.89%** (nhóm `cos >= 0.35`, gấp **3.3×**). Riêng trong tập `test_lsh_near_dup_pairs.csv` (`564` cặp nhân quả), LSH phát hiện nhiều cụm **4–5 tài khoản khác nhau đăng nguyên văn cùng một đoạn văn dài** trên cùng nhà hàng trong giai đoạn 12/2014–01/2015 (nhà hàng `56`, `1597`, `3876`, `4363`).

### 5.4. Các ca lỗi điển hình trên tập Test (`error_cases_b1_text.csv`)

| Loại ca lỗi | `review_id` (`prod`, ngày, sao) | `y_prob` | Từ / `cos` / `LSH` | Trích đoạn nguyên văn (`text_raw`) & Phân tích |
| :--- | :--- | :---: | :---: | :--- |
| **FN — Không copy, văn phong rất tự nhiên** | `yelpzip_0347659` (`3033`, 2014-10-19, 5★) | `0.0059` | 101 từ / `0.12` / `0.0` | *"I brought the family the other night. Not exactly the type of place I would expect to accomodate kids, but they did a hell of a job..."* — Chi tiết gia đình cụ thể, có phủ định, không copy; bộ lọc Yelp có thể lọc vì yếu tố ngoài văn bản (IP/tài khoản). |
| **FN — Câu siêu ngắn / ký tự rỗng** | `yelpzip_0463469` (`3876`, 2014-09-25, 3★) | `0.0001` | 0 từ / `0.00` / `0.0` | `":)"` (và `yelpzip_0331222`: `".."`) — Sau làm sạch còn 0 token, vector TF-IDF toàn 0. |
| **FN — Spam đa ngôn ngữ (tiếng Nhật)** | `yelpzip_0476615` (`1597`, 2014-12-08, 5★) | `0.0954` | 5 từ / `0.58` / `0.0` | *"ジョルジオ アルマーニアイウェアからブランドサングラス偽物..."* — Spam quảng cáo kính râm giả bằng tiếng Nhật; bộ làm sạch ASCII xóa ký tự Kanji/Kana khiến mô hình bỏ sót. |
| **FN — Copy-paste 100% bị B1 bỏ sót** | `yelpzip_0476471` (`1597`, 2014-12-29, 4★) | `0.2035` | 50 từ / **`1.00`** / **`1.00`** | *"Wonderful went for my birthday last week. Blood Orange margarita pitcher is good..."* — **4 tài khoản khác nhau (`82629, 82601, 22298, 6349`) đăng y hệt** trong 12 ngày! Văn phong giống người thật nên `B1+Text` bỏ sót, nhưng **LSH bắt trúng 100%**. Tương tự: `yelpzip_0568140` (`4735`) và `yelpzip_0525170` (`1241`). |
| **FP — Hợp lệ dùng mẫu câu khen giống nhau** | `yelpzip_0188419` (`56`, 2014-11-13, 5★) | `0.9756` | 3 từ / **`1.00`** / `0.0` | *"love this place!"* (và `yelpzip_0188466`: *"Always the best."*) — Review thật siêu ngắn, trùng y hệt câu khen phổ biến của hàng chục khách khác. |
| **FP — Hợp lệ cảm thán mạnh** | `yelpzip_0331347` (`2879`, 2014-09-09, 5★) | `0.9892` | 50 từ / `0.15` / `0.0` | *"Returned to Philly for a week-- ... Had a GREAT,,tasty burger--juicy..delicious---! ... All the food was EXCELLENT---"* — **14 dấu `!`** + nhiều từ IN HOA kích hoạt mạnh nhóm đặc trưng bề mặt. |

---

## 6. Giới hạn & Hướng cải thiện sau dự án

1. **Tín hiệu LSH chưa được đưa trực tiếp làm đặc trưng cấp review vào B1/B3:** Ca lỗi `yelpzip_0476471` / `yelpzip_0568140` chứng minh các cụm copy-paste 100% trên cùng nhà hàng vẫn lọt qua `B1` (và lọt cả `FP-Growth` nếu các tài khoản đó chỉ phối hợp trên 1–2 sản phẩm thay vì `>= 3`). Bổ sung 2 đặc trưng nhân quả `lsh_max_jaccard_diff_user` và `max_cos_same_prod_diff_user` ở mức review là hướng mở rộng trực tiếp có giá trị cao nhất.
2. **Lọc ký tự ngoài ASCII:** Bộ làm sạch hiện tại thiết kế cho tiếng Anh nên bỏ sót spam tiếng Nhật/tiếng Hoa (`yelpzip_0476615`); cần thêm cờ `non_ascii_ratio` làm đặc trưng bề mặt.
3. **Bản chất proxy label của Yelp:** Nhiều ca FN dài, tự nhiên (`yelpzip_0347659`, `yelpzip_0174502`) có thể bị bộ lọc Yelp ẩn do tiêu chí mạng xã hội/độ tin cậy tài khoản không có trong tập dữ liệu công khai; do đó không thể đạt Recall 100% chỉ từ văn bản.
4. **Backbone LightGBM của TV1:** Báo cáo Error Analysis này chạy trên backbone `LogisticRegression` (chốt của TV3 GĐ3, do môi trường cục bộ Python 3.14 không có wheel LightGBM). Ngay khi TV1 xuất file dự đoán Test B3 LightGBM (`review_id, y_prob`), chỉ cần chạy 1 lệnh dưới đây để sinh bảng Error Analysis tương ứng mà không phải sửa mã nguồn.

---

## 7. Danh mục đầu ra & lệnh tái lập

Toàn bộ kết quả và biểu đồ đã được xuất sẵn trong `reports/yelpzip_text_stage4/` để nhóm sử dụng trực tiếp:

| File | Nội dung |
| :--- | :--- |
| `reports/yelpzip_text_stage4/test_metrics_frozen.csv` | Điểm Validation tham chiếu & Test cuối (1 lần, ngưỡng khóa từ Val) |
| `reports/yelpzip_text_stage4/outcome_profile_{text_only,b1_text}.csv` | Hồ sơ ngôn ngữ & tương đồng của 4 nhóm TP / FN / FP / TN |
| `reports/yelpzip_text_stage4/error_taxonomy_{text_only,b1_text}.csv` | Thống kê định lượng từng nhóm nguyên nhân FN và FP |
| `reports/yelpzip_text_stage4/error_slices_by_text.csv` | AP / AUC / Recall / FPR theo độ dài, phủ định và mức tương đồng |
| `reports/yelpzip_text_stage4/error_cases_{text_only,b1_text}.csv` | Danh sách ca lỗi cụ thể (kèm `review_id` & trích đoạn gốc) |
| `reports/yelpzip_text_stage4/test_lsh_near_dup_pairs.csv` | 564 cặp gần trùng nhân quả liên quan đến tập Test cuối |
| `reports/yelpzip_text_stage4/stage4_summary.json` | Tóm tắt JSON kèm provenance (`git_head`, `seed`, ngưỡng khóa) |
| `reports/yelpzip_text_stage4/*.png` | 3 biểu đồ chất lượng báo cáo (LSH trade-off/S-curve, Val tuning, Test Error Analysis) |

```bash
# Chạy toàn bộ kiểm thử TV3 (GĐ1 + GĐ3 + GĐ4) và TV1 GĐ2
python -m pytest tests/test_text_stage1.py tests/test_text_stage3.py tests/test_text_stage4.py tests/test_pipeline_stage2.py -v

# Tái lập thực nghiệm Test 1 lần + Error Analysis nội dung (ngưỡng khóa từ Validation)
python scripts/run_tv3_stage4.py --config configs/text_stage4.json

# Dựng lại 3 biểu đồ từ CSV đã lưu
python scripts/tv3_stage4_figures.py

# (Tùy chọn) Chạy Error Analysis trên file dự đoán Test B3 chính thức của TV1
python scripts/run_tv3_stage4.py --external-predictions <duong_dan_test_preds.parquet> --external-threshold <nguong_val> --external-model-name TV1_B3_LightGBM
```
