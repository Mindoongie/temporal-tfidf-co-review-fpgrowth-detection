# Khai phá review bị bộ lọc Yelp ẩn (YelpNYC / YelpZip)

Bài tập lớn môn Khai phá dữ liệu, nhóm 5 người.

> **Câu hỏi:** Những review bị bộ lọc Yelp ẩn đi khác review bình thường ở điểm nào, nhìn từ năm góc khai phá: hành vi,
> văn bản, luật kết hợp và tập phổ biến, bất thường theo thời gian, và quan hệ user–nhà hàng? Ghép các góc đó lại có
> đoán tốt hơn không?

Kế hoạch đầy đủ: [Định hướng lại dự án](<Định hướng lại dự án phát hiện review giả trên Yelp.md>).
Vì sao đổi hướng: [Rà soát phản biện](<Rà soát phản biện dự án phát hiện review giả.md>).

## Trạng thái

Repo vừa được dọn: code, tài liệu và kết quả của hướng cũ (bộ 67k, thang B0–B3) đã xóa, chỉ giữ module dùng lại được,
xếp theo nhánh P1–P5.
**Đã xong bước 1 và 2** (tách dữ liệu, chia tập, gắn tuần, bộ phát triển). **P1–P5 đã xong bước 3 và 4**, kết quả trên
Validation (tỷ lệ bị lọc 9,6%): hành vi AP 0,188, thêm văn bản AP 0,240, thêm luật và nhóm vào hành vi AP 0,189 (không tăng đáng kể),
bất thường không nhãn tốt nhất AP 0,119, thêm P4 vào hành vi AP 0,186 (không tăng).
Xem [reports/behavior.md](reports/behavior.md), [reports/text.md](reports/text.md), [reports/patterns.md](reports/patterns.md)
và [reports/anomaly.md](reports/anomaly.md).
P5 đã xuất [7 đặc trưng đồ thị](docs/restaurant_graph_features.md), [đánh giá tìm lại nhóm giả lập](reports/restaurant_group_recovery.md)
và [xếp hạng nhóm theo mô hình đồ thị ngẫu nhiên](reports/restaurant_group_ranking.md) trên Validation.
Trên 64 nhóm giả lập (trùng thành viên từ 0,80), P5 tìm lại 59 nhóm và báo nhầm 4/16 đợt tăng hợp lệ, cách tìm nhóm chính thức của P3 được 3 nhóm và 11/16.
Bước 5 và 6 chưa làm.

## Cài đặt

Cần Python >= 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Dữ liệu

| Vai trò | Bộ | Có sẵn chưa |
|---|---|---|
| Bộ chính | YelpNYC: 354.363 review, 158.982 user, 914 nhà hàng, 10,27% bị lọc, 2004-10-20 → 2015-01-07 | `data/interim/yelpnyc/` |
| Kiểm tra thêm | Phần YelpZip ngoài NYC: 254.095 review, 4.130 nhà hàng, chỉ dùng ở bước 6 | `data/interim/yelpzip_other/` |
| Phát triển | 80 nhà hàng NYC chọn ngẫu nhiên, chỉ Train + Validation: 34.841 review | `data/interim/yelpnyc_dev/` |

`data/` không được commit, P1 gửi riêng thư mục `data/interim/` (khoảng 255 MB). Có file zip gốc thì tự tạo được cả ba bộ
(cần ~1 GB trống, file giải nén tạm tự xóa):

```bash
python scripts/make_yelpnyc.py --zip "đường/dẫn/Yelp-Dataset.zip"   # bước 1
python scripts/make_split.py                                        # bước 2
```

Đặc trưng và phân tích của P1–P5 (bước 3 và 4), chạy sau khi có dữ liệu:

```bash
python scripts/make_features.py behavior      # feat_behavior.parquet
python scripts/make_features.py text          # feat_text.parquet, khoảng 10 phút
python scripts/make_features.py patterns      # feat_patterns.parquet và 4 bảng nhóm, khoảng 1,5 phút
python scripts/make_features.py anomaly       # feat_anomaly.parquet, khoảng 4 phút
python scripts/analyze_behavior.py            # results/behavior_*.csv
python scripts/analyze_text.py                # results/text_*.csv
python scripts/analyze_patterns.py            # results/patterns_*.csv
python scripts/analyze_anomaly.py             # results/anomaly_*.csv, reports/figures/anomaly_*.png
python scripts/make_graph_features.py --dataset yelpnyc      # feat_graph.parquet
python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3  # outputs/graph_recovery/yelpnyc/
python scripts/rank_restaurant_groups.py --dataset yelpnyc --workers 2  # outputs/graph_ranking/yelpnyc/
```

Mã băm để đối chiếu giữa các máy, ranh giới chia tập và cách đọc dữ liệu: [docs/data.md](docs/data.md).

- **Nguồn:** bản phân phối lại của YelpZip / YelpNYC (Rayana & Akoglu, 2015), không phải bản chính thức và không phải YelpChi.
  SHA-256 của `Yelp-Dataset.zip`: `65f9ca0fc9f2937a0d419f2c6c771a7eec52d15e5ec96381812b09911b0102a7`.
  Nơi tải và ngày tải: *chưa ghi, P1 bổ sung*.
- **Nhãn:** `label = 1` nghĩa là review **bị bộ lọc tự động của Yelp ẩn**, không phải "review giả". Không có ai xác nhận
  review nào thật sự giả.
- Chi tiết chất lượng dữ liệu: [reports/data_quality_yelpnyc.md](reports/data_quality_yelpnyc.md).

## Năm nhánh và thư mục

Code nằm trong `src/`, mỗi nhánh một thư mục.

| Nhánh | Nội dung | Thư mục | Code có sẵn để dùng lại |
|---|---|---|---|
| **P1** Hành vi, tầng dữ liệu chung | Baseline hành vi và số sao | `data/`, `behavior/` | cửa vào dữ liệu (`data/dataset.py`), schema, mốc tuần, chia tập, kiểm rò rỉ, đặc trưng thô và hành vi |
| **P2** Văn bản | TF-IDF, phong cách, review gần trùng | `text/` | làm sạch văn bản, EDA, TF-IDF, MinHash/LSH |
| **P3** Luật kết hợp, tập phổ biến | Luật dẫn tới "bị lọc", nhóm user | `patterns/` | thuộc tính rời rạc, tổ hợp phổ biến, luật kết hợp, nhóm theo tuần |
| **P4** Bất thường, thời gian | Đột biến theo nhà hàng, Isolation Forest, LOF | `anomaly/` | đột biến theo ngày/tuần (`temporal.py`), điểm bất thường (`novelty.py`), ghép hai phần (`features.py`) |
| **P5** Quan hệ user–nhà hàng | Đồ thị hai phía, nhóm giả lập | `graph/` | đặc trưng đồ thị nhà hàng, tìm và xếp hạng nhóm theo tuần, đồng đánh giá theo cặp |
| Dùng chung | Metric, mô hình, nhóm giả lập | `eval/` | AP/AUC, LR/LightGBM, bơm và tìm lại nhóm giả lập |

Quy ước chung cho mọi nhánh: [docs/schema.md](docs/schema.md) (bảng dữ liệu) và [docs/snapshot.md](docs/snapshot.md)
(chỉ dùng dữ liệu tới hết tuần của review).

## Bắt đầu phần của bạn

1. **Đọc** mục 5, 6, 9 của [kế hoạch](<Định hướng lại dự án phát hiện review giả trên Yelp.md>), rồi [docs/data.md](docs/data.md)
   và [docs/schema.md](docs/schema.md).
2. **Lấy dữ liệu:** xin thư mục `data/interim/` từ P1 và đặt vào gốc repo, hoặc tự tạo từ file zip (mục Dữ liệu).
3. **Mở nhánh mới từ `main`**, không làm tiếp trên nhánh cũ theo tên người và không merge nhánh cũ vào (code cũ sẽ quay lại):

   ```bash
   git fetch origin
   git switch -c part3-patterns origin/main      # part1-behavior, part2-text, part4-anomaly, part5-graph
   ```

4. **Viết hàm đặc trưng** trong thư mục của nhánh. Thử trên `yelpnyc_dev`, ổn rồi mới chạy bộ chính:

   ```python
   from src.data.dataset import load_labels, load_reviews, save_features

   r = load_reviews("yelpnyc_dev")                         # không có nhãn
   save_features(my_features(r), "patterns", "yelpnyc_dev")  # review_id + cột có tiền tố của nhánh
   ```

5. **Viết test chống rò rỉ cho mỗi hàm đặc trưng** (bắt buộc). Mốc cắt phải là Chủ nhật, cắt giữa tuần sẽ báo lỗi oan:

   ```python
   import pandas as pd
   from src.data.leakcheck import check_future_invariance, check_label_invariance, check_order_invariance
   from src.data.mock import make_mock

   def test_my_features_no_leak():
       r = make_mock(seed=1)["reviews"]
       sundays = pd.date_range(r["timestamp"].min(), r["timestamp"].max(), freq="W-SUN")
       check_future_invariance(my_features, r, [sundays[len(sundays) // 2], sundays[-5]])
       check_label_invariance(my_features, r)
       check_order_invariance(my_features, r)      # review_id chứa nhãn, xem docs/data.md
   ```

   Thứ cần fit (TF-IDF, Isolation Forest...) thì fit trước trên Train rồi truyền vào hàm, không fit bên trong.
6. **Phân tích riêng (bước 4)** trả lời câu hỏi của nhánh, dùng `load_labels()` (chỉ có nhãn Train và Validation).

Nhánh của bạn xong bước 3 khi có file `feat_<nhánh>.parquet` của bộ chính và mọi test đều qua.

## Nguyên tắc

1. Đặc trưng của một review chỉ tính từ dữ liệu tới hết tuần của review đó.
2. Chia tập theo thời gian 70/15/15. Tập Test chỉ chạy một lần, ở cuối.
3. Metric chính là AP, kèm AUC và khoảng tin cậy. F1 và Precision@K dùng ngưỡng chọn trên Validation.
4. Báo cáo mọi kết quả đã định trước, kể cả kết quả âm tính.
5. Không dùng nhãn để tạo đặc trưng. Nhãn chỉ dùng để train và đối chiếu trên Train/Validation.
6. Viết "bị bộ lọc Yelp ẩn", không viết "review giả".
7. Code mới chỉ viết bằng Python. Không commit gì trong `data/` và `outputs/`.

## Tìm lại code cũ

Mọi file đã xóa khỏi repo vẫn còn trong git tại commit `0eebc06`:

```bash
git show 0eebc06:chốt.md
git checkout 0eebc06 -- scripts/run_pipeline.py
```
