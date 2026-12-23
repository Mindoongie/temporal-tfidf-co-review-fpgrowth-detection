# CLAUDE.md

BTL Khai phá dữ liệu: review bị bộ lọc Yelp ẩn khác review bình thường ở điểm nào. Trả lời và viết tài liệu bằng tiếng Việt.

**Nguồn sự thật:** `docs/plan.md` (kế hoạch đã chốt). README là bản tóm tắt kèm kết quả.
Khi code, docstring hoặc tài liệu khác mâu thuẫn với kế hoạch thì theo kế hoạch.

## Trạng thái

**Đã xong cả 6 bước.** Mô hình chính là LightGBM M2 (P1+P2). Còn lại: điền nơi tải và ngày tải vào `docs/data.md`, viết báo cáo và slide.

| Phần | Báo cáo | Bảng |
|---|---|---|
| P1 hành vi | `reports/behavior.md` | `results/behavior_*.csv` |
| P2 văn bản | `reports/text.md` | `results/text_*.csv` |
| P3 luật, tập phổ biến | `reports/patterns.md` | `results/patterns_*.csv` |
| P4 bất thường, thời gian | `reports/anomaly.md` | `results/anomaly_*.csv` |
| P5 quan hệ | `reports/restaurant_group_recovery.md`, `restaurant_group_ranking.md` | `results/graph_*.csv` |
| Bước 5: M1–M5 | `reports/models.md` | `results/models_*.csv` |
| Bước 6 | `reports/test.md`, `other_region.md` | `results/test_*.csv`, `other_region_*.csv` |

Code trong `src/`: `data/` và `behavior/` (P1), `text/` (P2), `patterns/` (P3), `anomaly/` (P4), `graph/` (P5), `eval/` (dùng chung), `demo/` (trang Thử viết review).

**Đặt tên theo P1–P5 và theo nội dung.** Không dùng tên người hay "giai đoạn"/"stage" cho file, hàm, cột, tài liệu.
Thang mô hình là M1–M5. Nhánh git theo phần, ví dụ `part1-behavior`.

## Lệnh

```bash
python -m pytest -q                                   # 191 test, khoảng 3–8 phút
python -m pytest -q tests/test_patterns_mining.py     # một file
python scripts/make_yelpnyc.py --zip <Yelp-Dataset.zip>   # bước 1: tạo lại yelpnyc, yelpzip_other
python scripts/make_split.py                          # bước 2: split.parquet, yelpnyc_dev; --other gắn tuần cho yelpzip_other
python scripts/make_features.py behavior              # bước 3: P1; text cho P2 (~10 phút), patterns cho P3 (~1,5 phút), anomaly cho P4 (~4 phút)
python scripts/make_graph_features.py --dataset yelpnyc   # bước 3: P5 (~20 giây)
python scripts/analyze_behavior.py                    # bước 4: P1; analyze_text.py, analyze_patterns.py, analyze_anomaly.py cho P2, P3, P4
python scripts/select_text_representation.py          # P2: chọn số chiều SVD, chỉ trên Train
python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3   # P5: tìm lại nhóm giả lập (~5 phút), ghi vào outputs/
python scripts/rank_restaurant_groups.py --dataset yelpnyc --workers 2    # P5: xếp hạng nhóm, ghi vào outputs/
python scripts/compare_models.py                      # bước 5: 28 mô hình; --reuse chấm lại không train, --seeds đo dao động do seed
python scripts/save_final_model.py                    # lưu LightGBM M2 vào outputs/models/, nạp lên dùng không cần train
python frontend/build.py                              # giao diện: xuất results/ ra frontend/web/data.js, rồi mở frontend/web/index.html; đặc tả ở docs/ui.md
python scripts/make_ui_data.py                         # gói dữ liệu cho trang tra cứu, ghi outputs/ui/ (~250 MB, có nguyên văn review), chỉ Train và Validation
python scripts/make_demo.py                            # trang Thử viết review: chuẩn bị outputs/demo/ (một lần); rồi python scripts/run_demo.py để mở
python scripts/evaluate_test.py --reuse               # bước 6: lập lại bảng từ điểm đã lưu; evaluate_other_region.py --reuse cho vùng ngoài NYC
```

## Quy tắc bắt buộc

- **Không nhìn tương lai:** đặc trưng của review chỉ tính từ dữ liệu tới hết tuần (Chủ nhật) của review đó. Mọi hàm đặc
  trưng mới phải có test qua `check_future_invariance`, `check_label_invariance` và `check_order_invariance` trong
  `src/data/leakcheck.py` (mẫu ở `docs/snapshot.md`).
- **Không phá hòa theo `review_id`, `user_id` hay thứ tự dòng:** file nguồn xếp review bị lọc trước, nên thứ tự đó chứa nhãn
  (`docs/data.md`).
- **Không dùng nhãn để tạo đặc trưng.** Nhãn chỉ dùng để train và đối chiếu trên Train/Validation.
- **Test NYC và vùng ngoài NYC đã chạy một lần ở bước 6, không chạy lại.** Không chỉnh mô hình, đặc trưng, ngưỡng hay tham số theo hai
  kết quả này. Chỉ được dùng `--reuse` để lập lại bảng.
- **Viết "bị bộ lọc Yelp ẩn", không viết "review giả".** Không gọi dữ liệu là YelpChi.
- Báo AP (chính) và AUC; không báo F1 ở ngưỡng 0,5. Kết quả âm tính vẫn báo cáo. `compute_all_metrics` chỉ tính F1 khi được yêu cầu:
  `tune_threshold=True` trên Validation, `threshold=<ngưỡng đã chốt>` trên Test.
- Khoảng tin cậy dùng `bootstrap_compare` trong `src/eval/metrics.py` với `groups=user_id`: 98,9% user có từ 2 review trở
  lên có mọi review cùng nhãn, nên lấy mẫu theo review sẽ cho khoảng hẹp giả tạo.
- Nhánh P4 lo chiều thời gian, P5 lo chiều quan hệ; mỗi nhánh không phụ thuộc kết quả của nhánh khác.
- Code viết bằng Python. Riêng `frontend/web/` dùng HTML, CSS, JavaScript thuần: không Node.js, không thư viện, không gọi mạng, phải mở được bằng
  cách bấm đúp `index.html`. Ngoại lệ: trang Thử viết review (`pages/try.js`) gọi server Python trên chính máy này (`scripts/run_demo.py`). Số trên trang lấy từ `data.js` hoặc gói `outputs/ui/`, không gõ tay.
- Không commit hay push khi chưa được yêu cầu. Không commit gì trong `data/` và `outputs/`.
- Sửa số trong báo cáo thì đối chiếu với bảng trong `results/`. Đổi kết quả thì sửa cả báo cáo, README và bảng.

## Dữ liệu

- `data/interim/yelpnyc/reviews.parquet`: 354.363 review, cột theo `REVIEWS` trong `src/data/schema.py`. `label = 1` là bị lọc.
- Đọc dữ liệu qua `src/data/dataset.py`: `load_reviews()` không kèm nhãn, `load_labels()` chặn nhãn Test,
  `load_features()` ghép 5 nhánh theo `review_id`.
- Lưu đặc trưng bằng `save_features(df, nhánh)`: file `feat_<nhánh>.parquet`, khóa `review_id`, quy ước ở `docs/schema.md`.
- Trong file nguồn `yelpzip.csv`, nhãn **-1 = bị lọc, 1 = hiển thị** (ngược với trực giác). Chỉ đọc qua `src/data/raw_loaders.py`.
- Ngày không có giờ. 82% user chỉ có 1–2 review, nên đặc trưng dựa trên nhóm user chỉ phủ được dưới 1% review.

## Bẫy trong code

- Import luôn từ `src.<thư mục>`, ví dụ `from src.data.snapshot import ...`. Chạy lệnh từ gốc repo; script dùng
  `scripts/_bootstrap.py` để tìm thấy `src`.
- Mốc tuần: `data/snapshot.py` dùng Chủ nhật 00:00, `data/temporal_split.py` dùng Chủ nhật 23:59:59. Cùng tuần, nhưng so
  sánh bằng trực tiếp sẽ lệch.
- Đặc trưng P2 nằm ở `text/text_features.py` và `text/near_duplicates.py`. `lsh_similarity.py` chỉ giữ hằng số băm và bản tính Jaccard
  trực tiếp để test đối chiếu.
- `patterns/itemsets.py`: `class_rules` và `rule_score` có đọc nhãn, chỉ dùng để phân tích ở bước 4, không đưa vào `feat_patterns`.
- `patterns/groups.py` giữ mọi nhóm. Đừng thêm giới hạn "N nhóm đầu": phần lớn nhóm bằng support nên sẽ phải cắt theo `user_id`.
- Bảng `results/graph_*.csv` được chép tay từ `outputs/graph_recovery/` và `outputs/graph_ranking/`, script không tự ghi.
