# TV5 (Chi) — Giai đoạn 3 trên YelpZip Validation

**Mục tiêu:** chốt ngưỡng Jaccard `τ` cho ghép nhóm 1–1 và đánh giá Synthetic
Collusion Injection trên Validation. **Không chấm Test.**

- Nguồn: `outputs/synthetic/yelpzip` (sinh bởi `scripts/run_synthetic_eval.py`)
- Script GĐ3: `scripts/run_tv5_stage3.py`
- Tài liệu phương pháp: [`docs/tv5_giai_doan_3.md`](../docs/tv5_giai_doan_3.md)
- Seed injection: `2026`; bơm **326** review (8 nhóm cấu kết + 2 control)
- FP-Growth: **258 candidate** không rỗng mới nhất
- Ground truth cấu kết: **8 nhóm**; control: **2 nhóm**

## Chốt ngưỡng

Lưới `τ = 0,20 → 0,90` (bước 0,05), ghép 1–1 bằng Hungarian assignment.
Tiêu chí: tối đa `micro_member_f1` với `Candidate Recall ≥ 0,50`; hòa thì ưu tiên
Candidate Recall cao hơn, rồi `τ` lớn hơn.

**τ chốt = 0,25.**

## Kết quả tại τ = 0,25

| Chỉ số | Giá trị |
|---|---:|
| Candidate Recall | **1,0000** (8/8) |
| Candidate Precision | **0,0310** (8/258) |
| Member micro P / R / F1 | **1,0000 / 0,4423 / 0,6133** |
| Member macro (mọi GT) P / R / F1 | **1,0000 / 0,4500 / 0,6083** |
| Jaccard trung bình cặp đã ghép | 0,4500 |
| Control bị gắn candidate | **2/2** |

### Top-K Recovery

| K | Theo support | Theo điểm B3 |
|---:|---:|---:|
| 10 | 0,0000 | 0,0000 |
| 20 | 0,0000 | 0,0000 |
| 50 | 0,3750 | 0,3750 |

### Tách theo loại

| Loại | GT | Khớp | Candidate Recall | Member micro P / R / F1 |
|---|---:|---:|---:|---:|
| `synthetic_attack` | 3 | 3 | 1,0000 | 1,0000 / 0,5500 / 0,7097 |
| `synthetic_promotion` | 5 | 5 | 1,0000 | 1,0000 / 0,3750 / 0,5455 |
| `synthetic_control` | 2 | 2 | 1,0000 | 1,0000 / 0,9375 / 0,9677 |

## Đọc kết quả

- Candidate FP-Growth thường là **tập con** của nhóm bơm (mỗi thành viên chỉ tham
  gia một phần sản phẩm), nên member precision = 1,0 nhưng member recall chỉ 0,44.
  Candidate Recall = 1,0 nghĩa là **có ứng viên chứa một phần nhóm**, không phải
  phục hồi đầy đủ mọi thành viên.
- Nếu dùng mức chặt `τ = 0,50`, Candidate Recall giảm còn **0,375** và member
  micro-F1 còn **0,3492**.
- Top-K theo support/điểm B3 chỉ đạt **0,375** trong top 50 → xếp hạng nhóm còn
  yếu, cần cải thiện ở GĐ4.
- Cả 2 nhóm control đều bị gắn candidate với Jaccard rất cao (trung bình 0,9375):
  không thể tách đợt tăng hợp lệ chỉ bằng sự tồn tại của nhóm ứng viên.
- Review-level (tham chiếu GĐ2): B0 Synthetic-only AP 0,1333; B1–B3 chỉ
  0,012–0,013. Đặc trưng nhóm hiện chưa bù được khoảng cách miền dữ liệu.

## B4 tùy chọn — Isolation Forest / LOF novelty

Fit không nhãn trên 47.249 review Train (34 đặc trưng B2/B3), chấm 10.384 review
Validation; điểm là percentile theo phân bố Train (cao hơn = bất thường hơn).

| Mô hình | Synthetic AUC | Synthetic AP | Mixed AUC | Mixed AP | Recall@mixed-threshold |
|---|---:|---:|---:|---:|---:|
| B3 Logistic Regression | 0,1376 | 0,0124 | **0,6690** | **0,2786** | 0,0085 |
| B4 · Isolation Forest | **0,7567** | **0,1303** | 0,5666 | 0,2149 | 0,5362 |
| B4 · LOF | 0,6629 | 0,0674 | 0,5561 | 0,1975 | **0,6681** |

- IF vượt B3 rất rõ trên Synthetic-only nhưng thua trên Mixed: B4 không dùng nhãn
  nên không thay thế được mô hình có giám sát.
- Control có điểm bất thường cao nhất (IF 0,9813; LOF 0,9496), cao hơn attack và
  promotion → B4 vẫn gắn cờ đợt tăng hợp lệ mạnh hơn nhóm thao túng.
- LOF yếu và chậm hơn (~40–50 giây so với ~5 giây) do đặc trưng zero-inflated và
  nhiều vector trùng; giữ làm kết quả âm tính.

## Artifact

| File | Nội dung |
|---|---|
| `stage3_tau_curve.csv` | Toàn bộ lưới τ và chỉ số |
| `stage3_summary.json` | Ngưỡng chốt + kết quả chi tiết |
| `stage3_group_recovery.json` | Cặp ghép 1–1, control, Top-K, theo loại |
| `stage3_report.md` | Báo cáo đọc nhanh |
| `b4_scores_val.csv` | Điểm B4 từng review Validation |
| `b4_comparison_val.csv`, `b4_summary.json`, `b4_report.md` | So sánh B4 với B3 |

Các file nằm trong `outputs/synthetic/yelpzip/` (không commit vì `outputs/` bị
gitignore); bản tóm tắt này được commit trong `reports/`.
