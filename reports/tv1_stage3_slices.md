# TV1 · GĐ3 — Lát dữ liệu tăng dần quy mô

Theo `chốt.md`, lát cắt tăng dần đi từ cỡ YelpChi lên YelpNYC (~359k). Nhóm chốt hai bộ: bộ chính 67k (`yelpzip`, cắt từ YelpZip đúng cỡ YelpChi) và `yelpnyc`. Mọi kết quả mô hình (AUC/AP) lấy từ bộ 67k; `yelpnyc` chỉ dùng để đo quy mô và kiểm tra giao thức.

Tạo `yelpnyc` bằng `python scripts/make_scale_slices.py --zip <Yelp-Dataset.zip>`. YelpZip đầy đủ chỉ được giải nén tạm để lọc nhà hàng NYC rồi xóa, không giữ trong `data/`. Lát là bộ interim đầy đủ (nhãn + văn bản, schema REVIEWS, cùng kiểu `review_id` với bộ 67k) ở `data/interim/yelpnyc/`, chạy được pipeline (`python scripts/run_pipeline.py --dataset yelpnyc`) và các script đo tài nguyên của TV2/TV4.

| Lát | Review | User | Nhà hàng | Khoảng thời gian | Tỷ lệ bị lọc | Review/user | Review của user ≥3 review | Review/nhà hàng | Mốc tuần (không rỗng) | review_id SHA |
|---|---|---|---|---|---|---|---|---|---|---|
| `yelpzip` | 67,413 | 32,845 | 200 | 2005-02-15 → 2015-01-10 | 15.29% | 2.05 | 51.8% | 337 | 478 | `1c75fcb2b981d451` |
| `yelpnyc` | 354,363 | 158,982 | 914 | 2004-10-20 → 2015-01-07 | 10.27% | 2.23 | 56.4% | 388 | 515 | `83d41f30a268e0bf` |

- `yelpnyc`: nhà hàng YelpZip ghép với 923 nhà hàng của `YelpNYC/Yelp Metadata.xlsx` theo dấu vân tay (ngày, số sao) bằng hàm của TV2: 914/923 nhà hàng (904 khớp chính xác, 10 khớp ≥ 90%). Lát lấy trọn review của các nhà hàng đó: 354,363 review, so với 359,052 review của bản YelpNYC gốc (9 nhà hàng không ghép được nằm trong phần chênh này).
- Hai bộ không giao nhau (0 review chung): bộ 67k được cắt từ phần YelpZip không dính YelpNYC.
- `review_id SHA` là băm tập review_id: hai máy tạo lát giống nhau thì giá trị trùng nhau.
- Kiểm tra giao thức snapshot trên từng bộ: [`tv1_stage3_protocol_audit.md`](tv1_stage3_protocol_audit.md).
