# CLAUDE.md

BTL Khai phá dữ liệu: review bị bộ lọc Yelp ẩn khác review bình thường ở điểm nào. Trả lời và viết tài liệu bằng tiếng Việt.

**Nguồn sự thật:** `Định hướng lại dự án phát hiện review giả trên Yelp.md` (kế hoạch đã chốt). README là bản tóm tắt.
Khi code, docstring hoặc `docs/` mâu thuẫn với kế hoạch thì theo kế hoạch.

## Trạng thái

Đã dọn hướng cũ. **Xong bước 1 và 2** (`split.parquet` đã khóa, bộ `yelpnyc_dev`, `yelpzip_other`, xem `docs/data.md`).
**P1–P5 xong bước 3 và 4** (`reports/behavior.md`, `text.md`, `patterns.md`, `anomaly.md`, `restaurant_group_recovery.md`,
`restaurant_group_ranking.md`, bảng trong `results/`). Bước 5 và 6 chưa làm. Code xếp theo nhánh trong `src/`:
`data/` và `behavior/` (P1), `text/` (P2), `patterns/` (P3), `anomaly/` (P4), `graph/` (P5), `eval/` (dùng chung).

**Đặt tên theo P1–P5 và theo nội dung.** Không dùng TV1–TV5, tên người, "giai đoạn"/"stage", hay thang B0–B4 cho file, hàm,
cột, tài liệu. Thang mô hình là M1–M5. Nhánh git theo phần, ví dụ `part1-behavior`.

## Lệnh

```bash
python -m pytest -q                                   # ~20 giây
python -m pytest -q tests/test_patterns_mining.py          # một file
python scripts/make_yelpnyc.py --zip <Yelp-Dataset.zip>   # bước 1: tạo lại yelpnyc, yelpzip_other
python scripts/make_split.py                          # bước 2: split.parquet, yelpnyc_dev
python scripts/make_features.py behavior              # bước 3: feat_behavior (P1); text cho P2 (~10 phút), patterns cho P3 (~1,5 phút), anomaly cho P4 (~4 phút)
python scripts/make_graph_features.py --dataset yelpnyc   # bước 3: feat_graph (P5, ~20 giây)
python scripts/analyze_behavior.py                    # bước 4: results/behavior_*.csv; analyze_text.py cho P2, analyze_patterns.py cho P3, analyze_anomaly.py cho P4
python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3   # bước 4 của P5: tìm lại nhóm giả lập (~5 phút), ghi vào outputs/
```

## Quy tắc bắt buộc

- **Không nhìn tương lai:** đặc trưng của review chỉ tính từ dữ liệu tới hết tuần (Chủ nhật) của review đó. Mọi hàm đặc
  trưng mới phải có test qua `check_future_invariance`, `check_label_invariance` và `check_order_invariance` trong
  `src/data/leakcheck.py`.
- **Không phá hòa theo `review_id`, `user_id` hay thứ tự dòng:** file nguồn xếp review bị lọc trước, nên thứ tự đó chứa nhãn
  (`docs/data.md`).
- **Không dùng nhãn để tạo đặc trưng.** Nhãn chỉ dùng để train và đối chiếu trên Train/Validation.
- **Không chạm tập Test** trước bước 6, kể cả để xem thử. Không chọn tham số bằng Test hoặc bằng vùng ngoài NYC.
- **Viết "bị bộ lọc Yelp ẩn", không viết "review giả".** Không gọi dữ liệu là YelpChi.
- Báo AP (chính) và AUC; không báo F1 ở ngưỡng 0,5. Kết quả âm tính vẫn báo cáo.
- Khoảng tin cậy dùng `bootstrap_compare` trong `src/eval/metrics.py` với `groups=user_id`: 98,9% user có từ 2 review trở
  lên có mọi review cùng nhãn, nên lấy mẫu theo review sẽ cho khoảng hẹp giả tạo.
- Nhánh P4 lo chiều thời gian, P5 lo chiều quan hệ; mỗi nhánh không phụ thuộc kết quả của nhánh khác.
- Code mới chỉ viết bằng Python. Không thêm Node.js.
- Không commit hay push khi chưa được yêu cầu. Không commit gì trong `data/` và `outputs/`.

## Dữ liệu

- `data/interim/yelpnyc/reviews.parquet`: 354.363 review, cột theo `REVIEWS` trong `src/data/schema.py`. `label = 1` là bị lọc.
- Đọc dữ liệu qua `src/data/dataset.py`: `load_reviews()` không kèm nhãn, `load_labels()` chặn nhãn Test.
- Lưu đặc trưng bằng `save_features(df, nhánh)`: file `feat_<nhánh>.parquet`, khóa `review_id`, quy ước ở `docs/schema.md`.
- Trong file nguồn `yelpzip.csv`, nhãn **-1 = bị lọc, 1 = hiển thị** (ngược với trực giác). Chỉ đọc qua `src/data/raw_loaders.py`.
- Ngày không có giờ. 82% user chỉ có 1–2 review, nên đặc trưng dựa trên nhóm user chỉ phủ được vài phần trăm review.
- Bộ 67k cũ đã bỏ vì chọn mẫu thiên lệch; không dùng lại.

## Bẫy trong code giữ lại

- Import luôn từ `src.<thư mục>`, ví dụ `from src.data.snapshot import ...`. Chạy lệnh từ gốc repo; script dùng
  `scripts/_bootstrap.py` để tìm thấy `src`.
- Mốc tuần: `data/snapshot.py` dùng Chủ nhật 00:00, `data/temporal_split.py` dùng Chủ nhật 23:59:59. Cùng tuần, nhưng so
  sánh bằng trực tiếp sẽ lệch.
- Đặc trưng P2 chính thức là `text/text_features.py` và `text/near_duplicates.py`. `tfidf_features.py`, `text_tuning.py`,
  `lsh_similarity.py` là code cũ, cột chưa có tiền tố `txt_`; LSH cũ bỏ qua xô lớn nên không nhân quả và tốn RAM.
- `patterns/itemsets.py`: `class_rules` và `rule_score` có đọc nhãn, chỉ dùng để phân tích ở bước 4, không đưa vào `feat_patterns`.
- `patterns/groups.py` giữ mọi nhóm. Đừng thêm giới hạn "N nhóm đầu": phần lớn nhóm bằng support nên sẽ phải cắt theo `user_id`.
- `scripts/evaluate_group_recovery.py`: chạy với `--dataset`. Chế độ `--run-dir` đọc artifact cũ, script tạo artifact đó đã xóa.
- `evaluation.tau` trong `configs/synthetic.yaml` được chọn trên bộ 67k cũ, không dùng. P5 chọn lại trên seed hiệu chỉnh được 0,80 (`ranking.match_tau`).

Code và tài liệu đã xóa nằm ở commit `0eebc06`.
