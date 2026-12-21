# Schema bảng trung gian

Định dạng: **Parquet** (mặc định, giữ kiểu dữ liệu) hoặc CSV UTF-8 (dự phòng). Luôn đọc/ghi qua
`src.data.io.read_table / write_table` để được ép kiểu và kiểm schema tự động. Định nghĩa gốc ở `src/data/schema.py`.

## Khóa chung

| Khóa | Kiểu | Ghi chú |
|---|---|---|
| `review_id` | string | khóa chính review. Bộ metadata (YelpNYC/Zip) không có id gốc nên sinh `<dataset>_<số thứ tự>` |
| `user_id` | string | |
| `product_id` | string | YelpChi gộp nhà hàng và khách sạn nên có tiền tố `res_` / `hotel_` |
| `snapshot_id` | string | `YYYY-MM-DD` của ngày cutoff |
| `group_id` | string | duy nhất toàn dự án, nên đặt `<method>_<snapshot_id>_<stt>`, vd `fpg_2011-06-05_00017` |

## Bảng

**`reviews`** (P1 xuất): `review_id, user_id, product_id, timestamp (ngày, 00:00), rating (Int8 1–5), text (gốc, chưa làm sạch), label (1 = filtered, 0 = recommended), label_raw, dataset`.
Nhãn Yelp là nhãn của bộ lọc, tức *nhãn gần đúng*.

**`snapshots`** (P1 xuất): `snapshot_id, cutoff, prev_cutoff, n_observed, n_batch`. Xem `docs/snapshot.md`.

**`split`** (P1 xuất, đã khóa): `review_id, split (train | val | test), snapshot_id (Chủ nhật cuối tuần của review)`.
Đọc kèm review bằng `src.data.dataset.load_reviews`. Xem `docs/data.md`.

**Nhóm ứng viên** (P3 xuất; P5 dùng cùng schema cho nhóm bơm giả lập với `method='synthetic'`).
Lưu dạng *dài*, không lưu list trong ô:

| Bảng | Khóa | Cột |
|---|---|---|
| `groups` | `group_id` | `snapshot_id, method, size, support` |
| `group_members` | `(group_id, user_id)` | |
| `group_products` | `(group_id, product_id)` | |
| `group_reviews` | `(group_id, review_id)` | review của thành viên trên sản phẩm chung, dùng để gộp `max/mean/count` về cấp review |

Nhóm tính tại snapshot nào thì chỉ được dùng dữ liệu `<=` cutoff của snapshot đó.

`python scripts/make_features.py patterns` ghi bốn bảng này cạnh `reviews.parquet`. Mỗi dòng của `groups` là một **phiên bản**, có
`group_id` dạng `fpg_<băm thành viên>@<tuần>`. Chỉ có phiên bản mới khi nhóm thay đổi. Muốn biết các nhóm còn hiệu lực ở tuần T: với mỗi
phần trước dấu `@`, lấy phiên bản mới nhất có `snapshot_id <= T`, rồi bỏ những dòng `support = 0` (nhóm đã rút).

**Đặc trưng**: mỗi nhánh một file `feat_<nhánh>.parquet`, khóa `review_id`, nằm cạnh `reviews.parquet` của bộ tương ứng
(`data/interim/yelpnyc/` hoặc `data/interim/yelpnyc_dev/`). Luôn lưu bằng `save_features`, hàm này kiểm mọi quy ước dưới đây
và không ghi file nếu sai:

```python
from src.data.dataset import save_features
save_features(df, "text", "yelpnyc_dev")   # bỏ tên bộ đi là ghi cho bộ chính
```

- Đủ mọi review của bộ (bộ chính: 354.363 dòng), mỗi review đúng một dòng. Thiếu giá trị thì để NaN, không bỏ dòng.
- Chỉ gồm `review_id` và các cột số. Không có nhãn, `split`, `snapshot_id`: tuần và tập lấy từ bảng `split`.
- Tên cột có tiền tố của nhánh, để ghép 5 file ở bước 5 không trùng tên:

| File | Nhánh | Tiền tố |
|---|---|---|
| `feat_behavior` | P1 | `beh_` hành vi user, `raw_` số sao của review, `prd_` thống kê nhà hàng |
| `feat_text` | P2 | `txt_` |
| `feat_patterns` | P3 | `pat_` tổ hợp thuộc tính phổ biến, `fpg_` nhóm user, `gcs_` không còn dùng |
| `feat_anomaly` | P4 | `tmp_` đột biến theo thời gian, `ano_` điểm bất thường |
| `feat_graph` | P5 | `gra_` quan hệ nhìn từ nhà hàng, `pair_` đồng đánh giá theo cặp |

Review không thuộc nhóm nào:
để giá trị đặc trưng nhóm là NaN/0 **kèm cờ** `<prefix>has_group = 0` ("không có bằng chứng nhóm").
