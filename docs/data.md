# Dữ liệu

## Nguồn

- **Tên gọi trong báo cáo:** YelpNYC / YelpZip (bản phân phối lại). Không gọi là YelpChi.
- **File gốc:** `Yelp-Dataset.zip`, 278.172.198 byte,
  SHA-256 `65f9ca0fc9f2937a0d419f2c6c771a7eec52d15e5ec96381812b09911b0102a7`.
- **Nơi tải:** [Science Data Bank](https://www.scidb.cn/en/detail?dataSetId=76673646fb7241f58aada7b9f24b25fe).
- **Ngày tải:** *P1 xác nhận.* File trên máy P1 có ngày tạo 05/12/2026.
- **Trích dẫn:** S. Rayana, L. Akoglu. *Collective Opinion Spam Detection: Bridging Review Networks and Metadata.* KDD 2015.
- **Trang của bản chính thức:** [YelpNYC](https://odds.cs.stonybrook.edu/?p=552), [YelpZip](https://odds.cs.stonybrook.edu/?p=562).
  Bản chính thức phát hành dạng file `metadata` và `reviewContent`; nhóm dùng bản đóng gói lại thành một file CSV, chưa rõ ai đóng gói.
- **Đối chiếu với bản chính thức:** `yelpzip.csv` có 608.458 review (chính thức 608.598, thiếu 140, chưa rõ lý do). Phần NYC
  có tỷ lệ bị lọc 10,27%, khớp bản chính thức.

## Nhãn

`label = 1` là review **bị bộ lọc tự động của Yelp ẩn**, `0` là được hiển thị. Không ai xác nhận review nào thật sự giả.
Trong file nguồn, nhãn `-1` là bị lọc và `1` là hiển thị; `src/data/raw_loaders.py` đã đổi lại.

### Bẫy: thứ tự `review_id` chứa sẵn nhãn

Trong file nguồn, review bị lọc của mỗi nhà hàng được xếp **trước** review hiển thị (đúng với cả 881 nhà hàng có mặt trong
Train và Validation), mà `review_id` là số thứ tự dòng. Trên Train, ở những ngày một nhà hàng có cả hai loại, review có `review_id` nhỏ nhất **luôn** bị lọc và review có `review_id` lớn
nhất **luôn** được hiển thị. `load_reviews()` sắp theo `(timestamp, review_id)` nên thứ tự dòng cũng lộ nhãn như vậy.

- Không dùng `review_id` hay thứ tự dòng để phá hòa giữa các review cùng ngày (`cumcount`, `shift`, `rank(method="first")`,
  `drop_duplicates(keep="first")`...). Review cùng ngày phải được đối xử như nhau.
- `user_id` cũng không ngẫu nhiên: trên Train, chỉ xếp hạng theo số thứ tự của user đã đoán được nhãn (AUC 0,71 sau khi lấy đúng
  chiều). Không sắp hay cắt danh sách theo `user_id`. `check_order_invariance` chưa kiểm được đường này.
- `check_label_invariance` **không** bắt được lỗi này. Mọi hàm đặc trưng phải qua thêm `check_order_invariance`
  (`src/data/leakcheck.py`), hàm này xáo thứ tự dòng và đánh lại `review_id`.

## Các bộ

Nằm trong `data/interim/`, không commit.

| Thư mục | Nội dung | Review | Nhà hàng | User | Dùng khi nào |
|---|---|---|---|---|---|
| `yelpnyc` | Bộ chính, đủ Train / Validation / Test | 354.363 | 914 | 158.982 | Chạy chính thức |
| `yelpnyc_dev` | 80 nhà hàng NYC chọn ngẫu nhiên, chỉ Train + Validation | 34.841 | 80 | 26.652 | Viết code, thử nhanh |
| `yelpzip_other` | Phần YelpZip ngoài NYC | 254.095 | 4.130 | 115.502 | Đã chấm một lần ở bước 6 |

- Nhà hàng NYC được nhận ra bằng dấu vân tay (ngày, số sao) vì hai bộ dùng mã khác nhau: ghép được 914/923 (904 khớp chính xác,
  10 trùng trên 90%). 9 nhà hàng còn lại không có trong YelpZip, nên `yelpzip_other` không phải loại thêm nhà hàng nào.
- 12,3% user của `yelpzip_other` cũng có mặt ở NYC; họ viết 23,4% số review của phần này.
- Bộ phát triển chỉ giữ review của 80 nhà hàng, nên lịch sử của user bị thiếu. **Không rút kết luận từ bộ này.**

## Chia tập (đã khóa)

Chia theo thời gian 70/15/15, cắt ở ranh giới tuần nên không tuần nào nằm ở hai tập.

| Tập | Từ | Đến | Review | Tỷ lệ |
|---|---|---|---|---|
| train | 2004-10-20 | 2013-12-29 | 247.270 | 69,8% |
| val | 2013-12-30 | 2014-07-20 | 54.786 | 15,5% |
| test | 2014-07-21 | 2015-01-07 | 52.307 | 14,8% |

`split.parquet` có 3 cột: `review_id`, `split`, `snapshot_id` (Chủ nhật cuối tuần của review).

## Tạo lại trên máy khác

```bash
python scripts/make_yelpnyc.py --zip "đường/dẫn/Yelp-Dataset.zip"   # bước 1: yelpnyc, yelpzip_other
python scripts/make_split.py                                        # bước 2: split.parquet, yelpnyc_dev
python scripts/make_split.py --other                                # gắn tuần cho yelpzip_other, cả bộ là "test"
```

Không có file zip thì chép nguyên thư mục `data/interim/` từ máy P1. Hai máy giống nhau khi các mã băm khớp:

| Đối tượng | Mã băm |
|---|---|
| `yelpnyc` (review_id) | `83d41f30a268e0bf` |
| `yelpzip_other` (review_id) | `6f89783c9bbfc1c5` |
| `split.parquet` | `57bfe303f078c829` |
| `yelpnyc_dev` (review_id) | `adf5929a59ee3bf4` |

Hai mã cuối được khóa trong `configs/default.yaml`; `make_split.py` dừng và không ghi gì nếu kết quả lệch.

## Cách đọc (P1–P5)

```python
from src.data.dataset import load_features, load_labels, load_reviews, save_features

r = load_reviews("yelpnyc_dev")   # thử nhanh
r = load_reviews()                # bộ chính: review + split + snapshot_id, không có nhãn
y = load_labels()                 # review_id, split, label của Train + Validation, để train và đối chiếu
x = load_features()               # ghép 5 file đặc trưng theo review_id, Train + Validation
save_features(df, "graph")        # ghi feat_graph.parquet, quy ước ở schema.md
```

- Ngày của review nằm ở cột `timestamp` (00:00, không có giờ).
- Đặc trưng tính cho **mọi** review, kể cả Test, và chỉ từ dữ liệu tới hết tuần của review ([snapshot.md](snapshot.md)).
- Thứ gì cần fit (TF-IDF, Isolation Forest...) thì chỉ fit trên Train.
- `load_labels` từ chối trả nhãn Test, trừ khi gọi với `final_test=True`. Chỉ hai script của bước 6 được làm vậy. Toàn bộ
  `yelpzip_other` cũng tính là Test. Đừng đọc thẳng `reviews.parquet` để lấy nhãn.
