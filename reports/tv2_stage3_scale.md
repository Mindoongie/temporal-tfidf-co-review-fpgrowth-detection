# TV2 · GĐ3 — Khả năng mở rộng của khai phá nhóm (B3) và đặc trưng cặp (B2)

- Nguồn: `data/raw/Yelp-Dataset/yelpzip.csv` (YelpZip đầy đủ). Lát cắt lồng nhau theo tập sản phẩm, lấy toàn bộ review của các sản phẩm được chọn. Các lát là bộ dữ liệu thật, mỗi bộ trọn vẹn: bộ 67k của pipeline, YelpZip ngoài NYC, YelpNYC (ghép được 914/923 nhà hàng, 904 khớp chính xác theo ngày + số sao, 10 khớp >= 90%) và YelpZip đầy đủ; mật độ đồng đánh giá là mật độ thật của từng bộ.
- Cấu hình khai phá mặc định: **s=3 · w=28 · tx=200**, giao dịch `product_window`, tập `closed`, mốc `W`, giới hạn mỗi mốc 120s / 4096 MB / 200,000 tập đóng.
- Mỗi bước chạy trong một tiến trình con riêng, giới hạn 1800s và trần RAM 2798 MB (80% RAM còn trống lúc bắt đầu, trên tổng 15.7 GB của máy; 12 CPU). Peak RSS là đỉnh bộ nhớ của tiến trình con đó (gồm cả đọc lát cắt). Các bước chạy tuần tự.
- Không nạp nhãn, không tính metric: đây chỉ là đo tài nguyên.

## 1. Lát cắt

| Lát | Review | User | Sản phẩm | Khoảng thời gian | Review/user | Review của user có ≥3 review | Review/sản phẩm | Số mốc tuần |
|---|---|---|---|---|---|---|---|---|
| pipeline_67k | 67,413 | 32,845 | 200 | 2005-02-15 → 2015-01-10 | 2.05 | 51.8% | 337 | 517 |
| yelpzip_ngoai_nyc | 254,095 | 115,502 | 4,130 | 2005-02-15 → 2015-01-10 | 2.20 | 55.8% | 62 | 517 |
| yelpnyc | 354,363 | 158,982 | 914 | 2004-10-20 → 2015-01-07 | 2.23 | 56.4% | 388 | 534 |
| yelpzip_full | 608,458 | 260,239 | 5,044 | 2004-10-20 → 2015-01-10 | 2.34 | 58.8% | 121 | 534 |

`Review/user` và tỷ lệ review của user có ≥ 3 review cho biết mật độ: khai phá nhóm chỉ có việc khi user có nhiều review, nên lát thưa thì chạy nhanh nhưng không phản ánh chi phí thật.

## 2. Thời gian và bộ nhớ

**Khai phá một lần (mốc cuối)**

| Lát | Review | Trạng thái | Thời gian (s) | Peak RSS (MB) | Riêng LCM (s) | Giao dịch (mốc cuối) | Nhóm tìm được | Nhóm giữ lại |
|---|---|---|---|---|---|---|---|---|
| pipeline_67k | 67,413 | ok | 1.2 | 151 | 0.1 | 7,874 | 225 | 225 |
| yelpzip_ngoai_nyc | 254,095 | ok | 9.1 | 261 | 1.0 | 24,205 | 825 | 500 |
| yelpnyc | 354,363 | ok | 13.8 | 322 | 2.3 | 31,568 | 1,074 | 500 |
| yelpzip_full | 608,458 | ok | 27.8 | 474 | 3.9 | 58,585 | 1,887 | 500 |

**Đặc trưng cặp B2 (theo mốc tuần)**

| Lát | Review | Trạng thái | Thời gian (s) | Peak RSS (MB) |
|---|---|---|---|---|
| pipeline_67k | 67,413 | ok | 57.5 | 153 |
| yelpzip_ngoai_nyc | 254,095 | ok | 140.4 | 241 |
| yelpnyc | 354,363 | ok | 259.6 | 387 |
| yelpzip_full | 608,458 | ok | 625.9 | 529 |

**Khai phá theo mốc tuần (giao thức pipeline)**

| Lát | Review | Trạng thái | Thời gian (s) | Peak RSS (MB) | Riêng LCM (s) | Giao dịch (mốc cuối) | Mốc khai phá | Ước lượng tổng (s) | Mốc chạm trần nhóm | Mốc chậm nhất (s) | Phiên bản nhóm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline_67k | 67,413 | ok | 455.1 | 223 | 35.1 | 7,874 | 509 |  | 0 | 0.88 | 404 |
| yelpzip_ngoai_nyc | 254,095 | timeout | 1200.4 | 347 |  |  | 505/509 | ≈ 1,228 |  |  |  |
| yelpnyc | 354,363 | timeout | 1200.5 | 399 |  |  | 475/526 | ≈ 1,815 |  |  |  |
| yelpzip_full | 608,458 | timeout | 1200.4 | 473 |  |  | 416/526 | ≈ 3,263 |  |  |  |

- yelpzip_ngoai_nyc: **timeout** — quá 1200s; đã xong 505/509 mốc trong 1188s, ước lượng tổng ≈ 1228s
- yelpnyc: **timeout** — quá 1200s; đã xong 475/526 mốc trong 1190s, ước lượng tổng ≈ 1815s
- yelpzip_full: **timeout** — quá 1200s; đã xong 416/526 mốc trong 1195s, ước lượng tổng ≈ 3263s

`Nhóm tìm được` là số tập đóng thỏa điều kiện trước khi cắt theo `max_groups` = 500; `Nhóm giữ lại` là sau khi cắt. LCM vẫn liệt kê đủ mọi tập nên thời gian đo được không bị trần này làm giảm. `Ước lượng tổng` chỉ có khi bước theo mốc tuần bị dừng vì quá thời gian.

## 3. Nhận xét

1. **Khai phá một lần (mốc cuối)**: lát lớn nhất chạy xong có 608,458 review, mất 28s, Peak RSS 474 MB. Hệ số tăng thời gian theo số review (độ dốc log–log) ≈ 1.45, tức trên tuyến tính.
2. **Đặc trưng cặp B2 (theo mốc tuần)**: lát lớn nhất chạy xong có 608,458 review, mất 626s, Peak RSS 529 MB. Hệ số tăng thời gian theo số review (độ dốc log–log) ≈ 1.04, tức gần tuyến tính.
3. **Khai phá theo mốc tuần (giao thức pipeline)**: lát lớn nhất chạy xong có 67,413 review, mất 455s, Peak RSS 223 MB. Hệ số tăng thời gian theo số review (độ dốc log–log) ≈ 0.88, tức gần tuyến tính (có dùng thời gian ước lượng cho lát bị dừng). Ước lượng cho lát chưa chạy xong: yelpzip_ngoai_nyc ≈ 0.3 giờ, yelpnyc ≈ 0.5 giờ, yelpzip_full ≈ 0.9 giờ. Không chạy xong ở: yelpzip_ngoai_nyc (timeout), yelpnyc (timeout), yelpzip_full (timeout).
4. Ở giao thức theo mốc tuần, LCM chỉ chiếm khoảng 8% thời gian (đo trên lát chạy xong: pipeline_67k); phần còn lại là dựng lại giao dịch từ đầu ở mỗi mốc. Dựng giao dịch tăng dần (chỉ cập nhật các cửa sổ có review mới) là hướng tối ưu rõ nhất nếu cần chạy trên dữ liệu lớn hơn.
5. Giao thức theo mốc tuần tốn khoảng 389 lần một lần khai phá ở mốc cuối (lát pipeline_67k), vì phải khai phá lại ở mọi mốc. Đây là cái giá của việc chống rò rỉ theo snapshot; một lần khai phá đơn lẻ thì rẻ ở mọi quy mô đã thử.
6. Ước lượng thời gian cho lát bị dừng dựa trên mô hình thời gian mỗi mốc = a + b × số review đã quan sát, khớp trên các mốc đã xong. Khi kiểm thử trên lát 67k (dừng sau 60s), ước lượng cao hơn thực đo khoảng 25–30%; lát càng chạy được nhiều mốc trước khi dừng thì ước lượng càng sát (yelpzip_ngoai_nyc: 505/509 mốc, yelpnyc: 475/526 mốc, yelpzip_full: 416/526 mốc). Thời gian đo cũng dao động theo tải của máy (các ứng dụng khác vẫn chạy), nên chỉ nên đọc theo bậc độ lớn.
