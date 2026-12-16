# TV1 · GĐ3 — Lát dữ liệu tăng dần quy mô

Tạo bằng `python scripts/make_scale_slices.py`. Mỗi lát là một bộ interim đầy đủ (nhãn + văn bản, schema REVIEWS, `review_id` gốc của YelpZip) ở `data/interim/<lát>/`, chạy được pipeline (`python scripts/run_pipeline.py --dataset <lát>`) và các script đo tài nguyên của TV2/TV4. Mỗi lát lấy trọn review của các nhà hàng được chọn, nên mật độ đồng đánh giá là mật độ thật của bộ đó.

| Lát | Review | User | Nhà hàng | Khoảng thời gian | Tỷ lệ bị lọc | Review/user | Review của user ≥3 review | Review/nhà hàng | Mốc tuần (không rỗng) | review_id SHA |
|---|---|---|---|---|---|---|---|---|---|---|
| `yelpzip` | 67,413 | 32,845 | 200 | 2005-02-15 → 2015-01-10 | 15.29% | 2.05 | 51.8% | 337 | 478 | `1c75fcb2b981d451` |
| `yelpzip_nonnyc` | 254,095 | 115,502 | 4,130 | 2005-02-15 → 2015-01-10 | 17.34% | 2.20 | 55.8% | 62 | 498 | `6f89783c9bbfc1c5` |
| `yelpnyc` | 354,363 | 158,982 | 914 | 2004-10-20 → 2015-01-07 | 10.27% | 2.23 | 56.4% | 388 | 515 | `83d41f30a268e0bf` |
| `yelpzip_full` | 608,458 | 260,239 | 5,044 | 2004-10-20 → 2015-01-10 | 13.22% | 2.34 | 58.8% | 121 | 516 | `a14b489736594bf1` |

- `yelpnyc`: nhà hàng YelpZip ghép với 923 nhà hàng của `YelpNYC/Yelp Metadata.xlsx` theo dấu vân tay (ngày, số sao) bằng hàm của TV2: 914/923 nhà hàng (904 khớp chính xác, 10 khớp ≥ 90%).
- `yelpzip` (bộ 67k của nhóm) được cắt từ phần YelpZip không dính YelpNYC: 67,413 review của nó nằm trong `yelpzip_nonnyc`, 0 nằm trong `yelpnyc`.
- `review_id SHA` là băm tập review_id: hai máy tạo lát giống nhau thì giá trị trùng nhau.
- Kiểm tra giao thức snapshot trên từng lát: [`tv1_stage3_protocol_audit.md`](tv1_stage3_protocol_audit.md).
