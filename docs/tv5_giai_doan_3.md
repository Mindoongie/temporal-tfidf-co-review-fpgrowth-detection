# TV5 (Chi) — Giai đoạn 3: Chốt ngưỡng τ & đánh giá Synthetic Injection trên Validation

Tài liệu này hoàn tất phần **Giai đoạn 3** của **TV5 (Chi)** theo
[`chốt.md`](../chốt.md): dùng Validation để chốt ngưỡng khớp nhóm Jaccard,
đánh giá phục hồi nhóm bằng ghép **1–1**, và báo cáo tách biệt
**Candidate Recall**, **Top-K Recovery**, **Precision/Recall thành viên**.
Test cuối vẫn giữ nguyên cho Giai đoạn 4.

---

## 1. Phạm vi & quy trình

| Thành phần | Quy ước |
|---|---|
| Dữ liệu đánh giá | Chỉ **Validation** đã bơm synthetic (GĐ2); không chấm Test |
| Ứng viên | Phiên bản FP-Growth **không rỗng, mới nhất** của mỗi `group_id` |
| Ground truth | Nhóm `synthetic_attack` + `synthetic_promotion`; `control` đo riêng |
| Ghép nhóm | Hungarian assignment 1–1 trên ma trận Jaccard thành viên |
| Ngưỡng | Quét `τ = 0,20 → 0,90`, bước `0,05` |
| Chốt τ | Tối đa `micro_member_f1`, ràng buộc `Candidate Recall ≥ 0,50`; hòa thì ưu tiên recall cao hơn, rồi τ lớn hơn |
| Tái lập | Đọc artifact GĐ2, không tính lại đặc trưng |

Module đánh giá: [`src/synthetic_injection.py`](../src/synthetic_injection.py)
(`group_recovery_curve`, `select_tau`, `top_k_recovery_by_score`).  
Script chạy: [`scripts/run_tv5_stage3.py`](../scripts/run_tv5_stage3.py).

### Vì sao ghép 1–1?

Nếu một cụm FP-Growth lớn được tính khớp cho nhiều nhóm bơm, Candidate Recall sẽ bị
thổi phồng. Hungarian assignment bắt mỗi ground-truth group và mỗi candidate dùng
tối đa một lần, nên không có hiện tượng đếm trùng.

### Các chỉ số

| Chỉ số | Ý nghĩa |
|---|---|
| `candidate_recall` | Tỷ lệ nhóm bơm có candidate `J(G, Ĝ) ≥ τ` |
| `candidate_precision` | Tỷ lệ candidate trong toàn bộ tập FP-Growth được ghép đúng |
| `micro_member_precision/recall/f1` | Gộp tất cả cặp đã ghép; dùng để chọn τ |
| `macro_member_*_all` | Trung bình trên **mọi** nhóm bơm; nhóm không ghép bị tính 0 |
| `mean_member_*` | Trung bình trên các cặp **đã ghép** (giữ tương thích GĐ2) |
| `top_k` theo support | Top-K candidate theo support FP-Growth |
| `top_k` theo điểm B3 | Top-K candidate theo max xác suất B3 trên review sau mốc khai phá |
| `control_matched` | Số nhóm đợt tăng hợp lệ bị gắn candidate (false alarm tầng nhóm) |

---

## 2. Kết quả trên YelpZip Validation (seed 2026)

Thiết lập GĐ2: Train 47.249 / Val 10.058 (chưa bơm) / Test 10.106 (không chạm);
bơm **326** review (8 nhóm cấu kết + 2 nhóm control; 235 review cấu kết,
91 review control). Sau khi tính đặc trưng, FP-Growth sinh **258 candidate**
không rỗng mới nhất.

### 2.1. Quét ngưỡng τ

| τ | Candidate Recall | Candidate Precision | Member micro P | Member micro R | Member micro F1 | Control bị gắn |
|---:|---:|---:|---:|---:|---:|---:|
| 0,20 | 1,0000 | 0,0310 | 1,0000 | 0,4423 | 0,6133 | 2/2 |
| **0,25** | **1,0000** | **0,0310** | **1,0000** | **0,4423** | **0,6133** | **2/2** |
| 0,30 | 0,7500 | 0,0233 | 1,0000 | 0,3654 | 0,5352 | 2/2 |
| 0,35 | 0,6250 | 0,0194 | 1,0000 | 0,3269 | 0,4928 | 2/2 |
| 0,40 | 0,6250 | 0,0194 | 1,0000 | 0,3269 | 0,4928 | 2/2 |
| 0,45 | 0,3750 | 0,0116 | 1,0000 | 0,2115 | 0,3492 | 2/2 |
| 0,50 | 0,3750 | 0,0116 | 1,0000 | 0,2115 | 0,3492 | 2/2 |
| 0,55 | 0,3750 | 0,0116 | 1,0000 | 0,2115 | 0,3492 | 2/2 |
| 0,60 | 0,2500 | 0,0078 | 1,0000 | 0,1346 | 0,2373 | 2/2 |
| 0,65 | 0,1250 | 0,0039 | 1,0000 | 0,0769 | 0,1429 | 2/2 |
| 0,70–0,90 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 1–2/2 |

**τ chốt = 0,25.** Đây là ngưỡng lớn nhất trong vùng có cùng micro-F1 cao nhất
(0,6133) và vẫn đạt Candidate Recall = 1,0. Nếu dùng mức tham chiếu chặt
**τ = 0,50** như GĐ2, Candidate Recall chỉ còn **0,375** và micro-F1 = **0,3492**.

### 2.2. Kết quả tại τ = 0,25

| Chỉ số | Giá trị |
|---|---:|
| Candidate Recall | **1,0000** (8/8 nhóm) |
| Candidate Precision | **0,0310** (8/258 candidate) |
| Member micro P / R / F1 | **1,0000 / 0,4423 / 0,6133** |
| Member macro (mọi GT) P / R / F1 | **1,0000 / 0,4500 / 0,6083** |
| Member P / R trung bình trên cặp đã ghép | 1,0000 / 0,4500 |
| Jaccard trung bình của cặp đã ghép | 0,4500 |
| Control bị gắn candidate | **2/2** |

### 2.3. Top-K Recovery tại τ = 0,25

| K | Theo support | Theo điểm B3 |
|---:|---:|---:|
| 10 | 0,0000 | 0,0000 |
| 20 | 0,0000 | 0,0000 |
| 50 | 0,3750 | 0,3750 |

Top-K theo support và theo điểm B3 chỉ phục hồi 3/8 nhóm trong top 50. Điều này
cho thấy **xếp hạng nhóm** là điểm yếu hiện tại, không chỉ ngưỡng ghép.

### 2.4. Tách theo loại nhóm

| Loại | GT | Khớp | Candidate Recall | Member micro P / R / F1 |
|---|---:|---:|---:|---:|
| `synthetic_attack` | 3 | 3 | 1,0000 | 1,0000 / 0,5500 / 0,7097 |
| `synthetic_promotion` | 5 | 5 | 1,0000 | 1,0000 / 0,3750 / 0,5455 |
| `synthetic_control` | 2 | 2 | 1,0000 | 1,0000 / 0,9375 / 0,9677 |

Nhóm `attack` được phục hồi thành viên tốt hơn `promotion`. Cả hai nhóm control
đều bị FP-Growth gắn candidate với Jaccard rất cao (trung bình 0,9375), nên
**không thể tách đợt tăng hợp lệ chỉ bằng sự tồn tại của nhóm ứng viên**; cần
dùng thêm tín hiệu hành vi/nội dung ở B3 và phân tích false alarm.

---

## 3. Đọc kết quả & giới hạn

1. **Candidate là tập con của nhóm bơm.** Vì mỗi thành viên chỉ tham gia 60–85%
   sản phẩm và FP-Growth chỉ thấy các cặp đồng đánh giá đủ support, candidate
   thường chứa 2–4 thành viên của nhóm 5–8 người. Vì vậy Jaccard thấp (0,29–0,67)
   nhưng member precision = 1,0; member recall chỉ 0,44. Không nên đọc
   Candidate Recall = 1,0 như "phục hồi đầy đủ nhóm".
2. **τ = 0,25 là ngưỡng chọn theo micro-F1 trên Validation**, không phải ngưỡng
   tối ưu cho mọi mục tiêu. Nếu ưu tiên độ chặt, dùng τ = 0,50 và chấp nhận
   Candidate Recall 0,375; nếu ưu tiên tìm đủ ứng viên, dùng τ = 0,25.
3. **Control bị gắn 2/2** là false alarm tầng candidate. Đây là giới hạn đã biết
   của FP-Growth trên đợt tăng hợp lệ; Giai đoạn 4 cần phân tích thêm trước khi
   kết luận "nhóm thao túng".
4. **Top-K còn yếu**: chỉ 3/8 nhóm nằm trong top 50 theo support hoặc điểm B3.
   Cần bổ sung heuristic xếp hạng nhóm (kích thước, support, GCS, burst, chênh
   lệch rating) hoặc mô hình group-level ở Giai đoạn 4.
5. **Review-level** (tham chiếu GĐ2): B0 có Synthetic-only AP 0,1333 nhờ rating
   1–2; B1–B3 chỉ 0,012–0,013 vì nhãn proxy Yelp và review bơm vào tài khoản cũ
   có lịch sử bình thường. Đặc trưng nhóm chưa bù được khoảng cách miền dữ liệu.
6. Kết quả chỉ từ **một seed injection trên Validation**; Giai đoạn 4 sẽ dùng
   seed/kịch bản tách biệt trên Synthetic Test và không dò lại ngưỡng trên Test.

---

## 4. B4 tùy chọn — Isolation Forest / LOF `novelty=True`

Thử nghiệm mở rộng của `chốt.md`: dò bất thường **không nhãn** trên 34 đặc trưng
B2/B3 (`pair_`, `fpg_`, `gcs_`, `tmp_`). Bộ dò fit trên **47.249 review Train**,
chấm **10.384 review Validation**; điểm được hiệu chuẩn thành percentile theo phân
bố Train (0–1, cao hơn = bất thường hơn). Không dùng nhãn, không chạm Test, không
tham gia chốt τ.

| Mô hình | Synthetic AUC | Synthetic AP | Mixed AUC | Mixed AP | Recall@mixed-threshold |
|---|---:|---:|---:|---:|---:|
| B3 Logistic Regression (tham chiếu) | 0,1376 | 0,0124 | **0,6690** | **0,2786** | 0,0085 |
| B4 · Isolation Forest | **0,7567** | **0,1303** | 0,5666 | 0,2149 | 0,5362 |
| B4 · LOF | 0,6629 | 0,0674 | 0,5561 | 0,1975 | **0,6681** |

Điểm bất thường trung bình theo loại (percentile):

| Mô hình | Nền | Attack | Promotion | Control |
|---|---:|---:|---:|---:|
| B4 · Isolation Forest | 0,6392 | 0,8759 | 0,8479 | **0,9813** |
| B4 · LOF | 0,6657 | 0,8251 | 0,7603 | **0,9496** |

Đọc kết quả:

- **Isolation Forest vượt B3 rất rõ trên Synthetic-only** (AP 0,1303 so với 0,0124;
  AUC 0,7567 so với 0,1376). Vì B4 học phân bố Train bình thường, các đặc trưng
  nhóm/burst hiếm gặp của review bơm bị coi là bất thường — trong khi B3 học nhãn
  proxy Yelp nên gần như không xếp hạng đúng review synthetic.
- **Nhưng B4 thua B3 trên Mixed** (AP 0,2149 so với 0,2786; AUC 0,5666 so với
  0,6690). B4 không dùng nhãn nên không học được tín hiệu nội dung/hành vi gắn với
  nhãn proxy; hai mục tiêu không thay thế nhau.
- **Control vẫn là điểm mù lớn nhất**: cả IF lẫn LOF cho control điểm bất thường
  cao nhất (0,9813 / 0,9496), cao hơn attack và promotion. Nghĩa là B4 cũng gắn
  cờ đợt tăng hợp lệ mạnh hơn nhóm thao túng — không thể dùng một mình để kết luận.
- **LOF yếu hơn và chậm hơn** (AP 0,0674; ~40–50 giây so với ~5 giây của IF) do ma
  trận B2/B3 zero-inflated và nhiều vector trùng khiến mật độ cục bộ mất ổn định.
  Đây là kết quả âm tính có chủ đích, không phải lỗi cài đặt.

Chạy lại:

```bash
python scripts/run_tv5_b4.py --run-dir outputs/synthetic/yelpzip
```

Artifact: `b4_scores_val.csv`, `b4_comparison_val.csv`, `b4_summary.json`,
`b4_report.md` (nằm trong `outputs/synthetic/yelpzip/`). Cấu hình nằm ở mục `b4`
của [`configs/synthetic.yaml`](../configs/synthetic.yaml).

---

## 5. Cách chạy lại

```bash
# 1) GĐ2: bơm synthetic + tính B2/B3 + xuất group_candidates.json
python scripts/run_synthetic_eval.py --source interim --dataset yelpzip \
  --tv5-config config/config_yelpzip.yaml --model logistic_regression

# 2) GĐ3: quét τ, chốt ngưỡng, xuất báo cáo
python scripts/run_tv5_stage3.py --run-dir outputs/synthetic/yelpzip

# 3) B4 tùy chọn: Isolation Forest / LOF novelty
python scripts/run_tv5_b4.py --run-dir outputs/synthetic/yelpzip

# 4) Kiểm thử
pytest tests/test_tv5_phase2.py tests/test_tv5_phase3.py \
  tests/test_tv5_phase3_script.py tests/test_tv5_b4_novelty.py -v
```

Kết quả GĐ3 nằm trong `outputs/synthetic/yelpzip/`:

| File | Nội dung |
|---|---|
| `stage3_tau_curve.csv` | Toàn bộ lưới τ và các chỉ số tương ứng |
| `stage3_summary.json` | Ngưỡng chốt, metric, kết quả chi tiết, review-level |
| `stage3_group_recovery.json` | Các cặp ghép 1–1, control, Top-K, tách theo loại |
| `stage3_report.md` | Báo cáo đọc nhanh |
| `b4_scores_val.csv` | Điểm B4 của từng review Validation |
| `b4_comparison_val.csv`, `b4_summary.json`, `b4_report.md` | So sánh B4 với B3 |

Cấu hình lưới τ và tiêu chí chọn nằm trong mục `evaluation` của
[`configs/synthetic.yaml`](../configs/synthetic.yaml).

---

## 6. Việc tiếp theo (Giai đoạn 4)

- Chạy **Synthetic Test** với seed/kịch bản tách biệt; áp dụng τ = 0,25 đã chốt,
  không dò lại trên Test.
- Bổ sung heuristic/model xếp hạng nhóm để cải thiện Top-K.
- Phân tích false alarm của control và viết phần giới hạn kết luận.
- B4 đã thử IF/LOF; hướng còn lại (tùy chọn) là **graph propagation** kết hợp điểm
  B3/B4 để giảm ưu tiên control, nếu còn thời gian.
