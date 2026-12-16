# TV1 · GĐ3 — Rà soát giao thức snapshot trên từng lát dữ liệu

Tạo bằng `python scripts/audit_snapshot_protocol.py`. Lát dữ liệu: [`tv1_stage3_slices.md`](tv1_stage3_slices.md). Giao thức: [`docs/snapshot.md`](../docs/snapshot.md); mô tả các phép kiểm: [`docs/tv1_giai_doan_3.md`](../docs/tv1_giai_doan_3.md).

## 1. Cấu hình của nhóm

| Khóa | Đồng nhất | Giá trị |
|---|---|---|
| `seed` | OK (7 vị trí) | 42 |
| `snapshot_freq` | OK (8 vị trí) | "W" |
| `split` | OK (4 vị trí) | {"train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "align_boundary": true} |

Vị trí được đối chiếu: `configs/pipeline.yaml`, `configs/default.yaml`, `config/config.yaml`, `config/config_yelpzip.yaml`, `configs/text_stage3.json` (xem `drm.repro.CONFIG_KEYS`).

## 2. Kiểm tra trên từng lát

| Lát | Review | Chỉ có ngày | Bảng snapshot | Mốc T_k TV1 = TV3 = TV4 = TV5 | Split giữa hai lô | mined_through trên lưới |
|---|---|---|---|---|---|---|
| `yelpzip` | 67,413 | OK | OK (478 mốc) | OK (lệch 0) | OK | OK (404 phiên bản) |
| `yelpzip_nonnyc` | 254,095 | OK | OK (498 mốc) | OK (lệch 0) | OK | chưa chạy khai phá |
| `yelpnyc` | 354,363 | OK | OK (515 mốc) | OK (lệch 0) | OK | chưa chạy khai phá |
| `yelpzip_full` | 608,458 | OK | OK (516 mốc) | OK (lệch 0) | OK | chưa chạy khai phá |

Ranh giới Train/Val/Test (TV5, `align_boundary`) trên từng lát:

| Lát | Train | Val | Test | Hết Train | Đầu Val | Hết Val | Đầu Test |
|---|---|---|---|---|---|---|---|
| `yelpzip` | 47,249 (70.1%) | 10,058 (14.9%) | 10,106 (15.0%) | 2013-10-06 | 2013-10-07 | 2014-06-01 | 2014-06-02 |
| `yelpzip_nonnyc` | 177,242 (69.8%) | 39,149 (15.4%) | 37,704 (14.8%) | 2014-01-12 | 2014-01-13 | 2014-07-27 | 2014-07-28 |
| `yelpnyc` | 247,270 (69.8%) | 54,786 (15.5%) | 52,307 (14.8%) | 2013-12-29 | 2013-12-30 | 2014-07-20 | 2014-07-21 |
| `yelpzip_full` | 425,216 (69.9%) | 91,543 (15.0%) | 91,699 (15.1%) | 2014-01-05 | 2014-01-06 | 2014-07-20 | 2014-07-21 |

## 3. Bất biến tương lai tại nhiều mốc

Lát `yelpzip`. Pipeline mặc định chỉ kiểm 2 mốc (hết Train, hết Val); ở đây chạy lại các stage trên dữ liệu cắt cụt tại 6 mốc snapshot khác, trải đều theo số review: 2010-04-18, 2011-06-12, 2012-05-13, 2013-03-10, 2013-11-03, 2014-06-15. Đặc trưng của mọi review có timestamp ≤ mốc phải giữ nguyên.

| Stage | Mốc | Review kiểm | Cột kiểm |
|---|---|---|---|
| pairs | 2010-04-18 | 9,637 | 6 |
| pairs | 2011-06-12 | 19,334 | 6 |
| pairs | 2012-05-13 | 29,022 | 6 |
| pairs | 2013-03-10 | 38,732 | 6 |
| pairs | 2013-11-03 | 48,293 | 6 |
| pairs | 2014-06-15 | 57,944 | 6 |
| group | 2010-04-18 | 9,637 | 15 |
| group | 2011-06-12 | 19,334 | 15 |
| group | 2012-05-13 | 29,022 | 15 |
| group | 2013-03-10 | 38,732 | 15 |
| group | 2013-11-03 | 48,293 | 15 |
| group | 2014-06-15 | 57,944 | 15 |
| temporal | 2010-04-18 | 9,637 | 16 |
| temporal | 2011-06-12 | 19,334 | 16 |
| temporal | 2012-05-13 | 29,022 | 16 |
| temporal | 2013-03-10 | 38,732 | 16 |
| temporal | 2013-11-03 | 48,293 | 16 |
| temporal | 2014-06-15 | 57,944 | 16 |

Kết quả: **không stage nào đổi đặc trưng khi bỏ dữ liệu tương lai** (18 phép kiểm, 626s; cấu trúc bảng và 404 phiên bản nhóm cũng đạt).

## 4. Rủi ro: dữ liệu có giờ trong ngày

Mỗi module biểu diễn mốc quyết định T_k theo cách riêng. Với Yelp (chỉ có ngày) chúng trùng nhau trên mọi lát (mục 2). Nếu dữ liệu có giờ trong ngày, một review lúc 15:00 Chủ nhật bị xếp khác lô:

| timestamp | TV1 (make_cutoffs) | TV3 (lsh_similarity) | TV5 (assign_snapshot_cutoff) | TV4 (group-temporal.mjs) |
|---|---|---|---|---|
| 2014-06-01 00:00:00 | 2014-06-01 00:00:00 | 2014-06-01 00:00:00 | 2014-06-01 23:59:59 | 2014-06-01 23:59:59.999000 |
| 2014-06-01 15:00:00 | 2014-06-08 00:00:00 | 2014-06-01 00:00:00 | 2014-06-01 23:59:59 | 2014-06-01 23:59:59.999000 |

TV1 xếp review 15:00 vào lô tuần sau, TV4/TV5 vào lô tuần này, còn TV3 đặt mốc quyết định *trước* chính review đó. Vì vậy pipeline nay dừng ngay khi gặp timestamp có giờ (`drm.snapshot.assert_date_only`); muốn dùng bộ dữ liệu có giờ thì phải thống nhất lại một cách biểu diễn T_k cho cả nhóm trước.
