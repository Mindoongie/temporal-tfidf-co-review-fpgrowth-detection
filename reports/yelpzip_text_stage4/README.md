# Lanh (TV3) — Kết quả & Biểu đồ Giai đoạn 4 (`yelpzip`)

Thư mục này chứa toàn bộ đầu ra bảng số liệu (CSV/JSON) và 3 biểu đồ chất lượng báo cáo của **TV3 — Giai đoạn 4** (chạy 1 lần duy nhất trên tập Test cuối với cấu hình & ngưỡng đóng băng từ Validation).

Báo cáo phân tích đầy đủ xem tại [`docs/lanh_giai_doan_4.md`](../../docs/lanh_giai_doan_4.md).

## Tóm tắt nhanh các biểu đồ

1. **`lsh_recall_runtime_tradeoff.png`** — Đánh đổi Recall vs thời gian chạy của 9 cấu hình LSH tại $\tau = 0.5$ và đối chiếu đường cong S-curve thực nghiệm vs lý thuyết $1-(1-s^r)^b$.
2. **`text_tuning_val_comparison.png`** — So sánh Average Precision trên Validation giữa các biểu diễn n-gram/văn bản (đơn lẻ và khi ghép vào nền B1 nhân quả của TV5).
3. **`error_analysis_test.png`** — Phân bố các nhóm lỗi nội dung FN/FP và đường biến thiên Recall / FPR / AP theo độ dài review trên tập Test cuối (`10,106` review).

## Tái lập

```bash
python scripts/run_tv3_stage4.py --config configs/text_stage4.json
python scripts/tv3_stage4_figures.py
```
