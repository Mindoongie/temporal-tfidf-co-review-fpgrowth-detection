# CLAUDE.md

BTL Khai phá dữ liệu: review bị bộ lọc Yelp ẩn khác review bình thường ở điểm nào. Trả lời và viết tài liệu bằng tiếng Việt.

**Nguồn sự thật:** `Định hướng lại dự án phát hiện review giả trên Yelp.md` (kế hoạch đã chốt). README là bản tóm tắt.
Khi code, docstring hoặc `docs/` mâu thuẫn với kế hoạch thì theo kế hoạch.

## Trạng thái

Đã dọn hướng cũ. **Xong bước 1 và 2** (`split.parquet` đã khóa, bộ `yelpnyc_dev`, `yelpzip_other`, xem `docs/data.md`);
chưa có đặc trưng nhánh nào. Code còn lại là module cũ dùng lại được, đã xếp vào thư mục của từng nhánh
trong `src/`: `data/` và `behavior/` (P1), `text/` (P2), `patterns/` (P3), `anomaly/` (P4), `graph/` (P5),
`eval/` (dùng chung).

**Đặt tên theo P1–P5 và theo nội dung.** Không dùng TV1–TV5, tên người, "giai đoạn"/"stage", hay thang B0–B4 cho file, hàm,
cột, tài liệu. Thang mô hình là M1–M5. Nhánh git theo phần, ví dụ `part1-behavior`.

## Lệnh

```bash
python -m pytest -q                                   # ~20 giây
python -m pytest -q tests/test_patterns_mining.py          # một file
npm test                                              # chỉ cho anomaly/temporal.mjs
python scripts/make_yelpnyc.py --zip <Yelp-Dataset.zip>   # bước 1: tạo lại yelpnyc, yelpzip_other
python scripts/make_split.py                          # bước 2: split.parquet, yelpnyc_dev
```

## Quy tắc bắt buộc

- **Không nhìn tương lai:** đặc trưng của review chỉ tính từ dữ liệu tới hết tuần (Chủ nhật) của review đó. Mọi hàm đặc
  trưng mới phải có test qua `check_future_invariance` và `check_label_invariance` trong `src/data/leakcheck.py`.
- **Không dùng nhãn để tạo đặc trưng.** Nhãn chỉ dùng để train và đối chiếu trên Train/Validation.
- **Không chạm tập Test** trước bước 6, kể cả để xem thử. Không chọn tham số bằng Test hoặc bằng vùng ngoài NYC.
- **Viết "bị bộ lọc Yelp ẩn", không viết "review giả".** Không gọi dữ liệu là YelpChi.
- Báo AP (chính) và AUC; không báo F1 ở ngưỡng 0,5. Kết quả âm tính vẫn báo cáo.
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
- Cột của `BehaviorFeatureExtractor` và `src/text/` chưa có tiền tố nhánh (`beh_`, `txt_`...), phải đổi tên trước khi lưu.
- `BehaviorFeatureExtractor` (P1) còn kèm TF-IDF và thống kê văn bản, phần thuộc P2 trong kế hoạch mới.
- `patterns/group_features.py` còn tính `gcs_*` (độ giống văn bản trong nhóm), phần mà kế hoạch mới không dùng.
- `scripts/evaluate_group_recovery.py` đọc artifact của một lần bơm giả lập; script tạo artifact đó đã xóa, P5 cần viết lại.
- `evaluation.tau` trong `configs/synthetic.yaml` được chọn trên bộ 67k cũ, phải chọn lại.

Code và tài liệu đã xóa nằm ở commit `0eebc06`.
