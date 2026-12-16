# TV1 · Giai đoạn 3 — Tái lập, lát dữ liệu tăng dần & rà soát giao thức snapshot

Việc của TV1 trong GĐ3 (theo `chốt.md`):

1. Chuẩn hóa file cấu hình và seed để tái lập.
2. Tạo các lát dữ liệu tăng dần kích thước để TV4 đo Scalability.
3. Rà soát lại giao thức cập nhật snapshot trên từng lát.

Toàn bộ thực hiện trên **Validation**; không phép kiểm nào đọc nhãn Test hay chấm Test.

## 1. Tái lập

### Cấu hình và seed

`drm.repro.config_consistency` đối chiếu cùng một khóa ở mọi file cấu hình của nhóm. Pipeline in cảnh báo khi các
giá trị lệch nhau và ghi kết quả vào `run_summary.json`.

| Khóa | Vị trí | Giá trị hiện tại |
|---|---|---|
| seed | `configs/pipeline.yaml`, `configs/default.yaml`, `config/config.yaml` (`random_seed`, `random_state` LightGBM/LR), `config/config_yelpzip.yaml`, `configs/text_stage3.json` | 42 ở cả 7 vị trí |
| tần suất snapshot | `pipeline.yaml` (`snapshot_freq`, `groups.mining_freq`), `default.yaml`, TV5 (split + B1, 2 file), `text_stage3.json` | `W` ở cả 8 vị trí |
| tỷ lệ chia | `pipeline.yaml`, 2 file của TV5, `text_stage3.json` | 0.70 / 0.15 / 0.15, `align_boundary` |

Thay `np.random.seed` bằng `drm.config.set_seed`, cố định cả `random`, `numpy` và `PYTHONHASHSEED` cho tiến
trình con. Seed của bộ bơm synthetic (TV5, `configs/synthetic.yaml`, 2026) cố ý tách riêng. GĐ4 sẽ dùng một seed
khác cho Synthetic Test.

### Khóa cache (lỗi đã sửa)

Trước GĐ3, mã cache của pipeline chỉ tính từ dữ liệu và mục `stages` của `pipeline.yaml`. Sửa `configs/default.yaml`
(mục `mining` của TV2), `configs/temporal-stage2.json` (TV4) hay code của stage đều không làm đổi khóa. Hậu quả
cụ thể: sau khi ghép GCS chính thức của TV3 ở GĐ3, máy nào đã có cache sẽ tiếp tục dùng bảng `gcs_*` bản tham chiếu
cũ mà không báo gì. Nay khóa gồm thêm `drm.repro.feature_inputs`:

- nội dung mục `mining` của `tx_config` và nội dung file cấu hình thời gian của TV4;
- băm mã nguồn các stage (`drm.repro.STAGE_SOURCES`: `drm/snapshot.py`, `drm/stages/*`, `rmd/tv2/*`,
  `text_pipeline/{preprocess,lsh_similarity}.py`, `group-temporal.mjs`, `temporal.mjs`), có chuẩn hóa xuống dòng
  CRLF/LF để máy Windows và máy khác cho cùng giá trị.

### Dấu vết lần chạy

Mục `provenance` mới trong `run_summary.json` gồm: commit git và cờ có sửa chưa commit, seed, dấu vân tay dữ liệu,
băm mã stage, SHA1 của từng file cấu hình, cấu hình thực chạy, phiên bản Python/Node/numpy/pandas/sklearn/LightGBM/
scipy/pyarrow. Kết quả Test cuối ở GĐ4 nên kèm mục này.

### Kiểm chứng

Chạy pipeline đầy đủ hai lần trên `yelpzip`:

- lần 1 trong một thư mục làm việc tạm, không có cache;
- lần 2 trong repo, với khóa cache mới nên mọi stage được tính lại.

Hai lần chạy ở hai tiến trình khác nhau, với `PYTHONHASHSEED` ngẫu nhiên mặc định. Mọi chỉ số Validation của
B0–B3 × LR/LightGBM **trùng tuyệt đối** (chênh lệch lớn nhất 0.0, không tính thời gian huấn luyện).

## 2. Lát dữ liệu tăng dần

`python scripts/make_scale_slices.py` tạo các lát dưới đây (cách đặt file nguồn: `docs/data.md`).

| Lát | Review | User | Nhà hàng | Tỷ lệ bị lọc |
|---|---|---|---|---|
| `yelpzip` | 67,413 | 32,845 | 200 | 15.29% |
| `yelpzip_nonnyc` | 254,095 | 115,502 | 4,130 | 17.34% |
| `yelpnyc` | 354,363 | 158,982 | 914 | 10.27% |
| `yelpzip_full` | 608,458 | 260,239 | 5,044 | 13.22% |

Đặc điểm của các lát:

- **Dữ liệu đầy đủ:** mỗi lát là bộ interim có nhãn, văn bản và `review_id` gốc, nên chạy được cả pipeline
  (`run_pipeline.py --dataset <lát>`), không chỉ đo tài nguyên.
- **Lồng nhau:** `yelpzip` ⊂ `yelpzip_nonnyc` ⊂ `yelpzip_full` và `yelpnyc` ⊂ `yelpzip_full`.
- **Lấy trọn theo nhà hàng:** mỗi lát lấy toàn bộ review của các nhà hàng được chọn, nên mật độ đồng đánh giá là
  mật độ thật của bộ đó.
- **Khớp với TV2:** nhận diện YelpNYC bằng hàm ghép dấu vân tay của TV2 (`scripts/tv2_stage3_scale.py::nyc_products`),
  nên số liệu trùng với `reports/tv2_stage3_scale.md`.

Chi tiết và băm `review_id` để đối chiếu giữa các máy: [`reports/tv1_stage3_slices.md`](../reports/tv1_stage3_slices.md).

**Gợi ý cho TV4:** phép đo hiện tại chạy trên tiền tố thời gian 10% / 30% / 100% của bộ 67k. Có thể truyền thẳng các
lát này vào, hoặc vào `tv2_stage3_scale.py --inputs`. TV2 đã đo được rằng khai phá theo mốc tuần chạy quá 1200s
từ lát 254k trở lên (ước lượng ≈ 0.9 giờ cho 608k). Vì vậy đo cả pipeline trên lát lớn cần nới giới hạn thời gian,
hoặc đặt `mining_freq: M` (đánh đổi đã ghi trong `docs/pipeline.md`).

## 3. Rà soát giao thức snapshot

`python scripts/audit_snapshot_protocol.py` xuất báo cáo
[`reports/tv1_stage3_protocol_audit.md`](../reports/tv1_stage3_protocol_audit.md) và
`outputs/tv1_stage3/protocol_audit.json`.

| Phép kiểm | Nội dung | Kết quả |
|---|---|---|
| Chỉ có ngày | Không timestamp nào có giờ trong ngày | Đạt cả 4 lát |
| Bảng snapshot | `snapshots.parquet` khớp bảng tính lại; mốc là Chủ nhật, tăng ngặt; mỗi review thuộc đúng một lô | Đạt cả 4 lát (478 / 498 / 515 / 516 mốc) |
| Mốc T_k thống nhất | T_k của từng review theo TV1 (`make_cutoffs`), TV3 (`lsh_similarity`), TV5 (`assign_snapshot_cutoff`), TV4 (công thức `stage2Weekly` của `group-temporal.mjs`) | Lệch 0 review trên cả 4 lát (tổng 1,284,329 review) |
| Split giữa hai lô | Ranh giới Train/Val và Val/Test của TV5 nằm giữa hai lô khác nhau; `verify_no_leakage` | Đạt cả 4 lát |
| Lưới `mined_through` | Mọi phiên bản nhóm khai phá đúng tại một mốc snapshot | Đạt (404 phiên bản, `yelpzip`) |
| Bất biến tương lai nhiều mốc | Chạy lại pairs / group (+GCS chính thức TV3) / temporal trên dữ liệu cắt cụt tại 6 mốc trải đều theo số review (2010-04-18 → 2014-06-15), ngoài 2 mốc split mà pipeline vẫn kiểm | Đạt 18/18 (`yelpzip`, 626s) |

Một số ghi chú về phạm vi:

- **Kiểm tra nhiều mốc chỉ chạy trên `yelpzip`.** Mỗi lần kiểm phải khai phá lại theo mốc tuần, mà bước này đã quá
  1200s ngay từ lát 254k. Các lát lớn được kiểm phần cấu trúc và giao thức (5 dòng đầu của bảng).
- **Mốc 2014-06-15 nằm trong khoảng Test.** Phép kiểm này chỉ tính lại đặc trưng không nhãn và so hai bảng với
  nhau, không đọc nhãn và không chấm Test.

### Rủi ro còn lại: dữ liệu có giờ trong ngày

Mỗi module biểu diễn T_k một kiểu:

| Module | T_k |
|---|---|
| TV1, TV3 | Chủ nhật 00:00 |
| TV5 | Chủ nhật 23:59:59 |
| TV4 | Chủ nhật 23:59:59.999 UTC |

Với Yelp (chỉ có ngày), bốn cách trùng nhau. Nếu dữ liệu có giờ, một review lúc 15:00 Chủ nhật sẽ bị xếp khác lô:

- TV1 đưa nó vào lô tuần sau;
- TV4 và TV5 đưa vào lô tuần này;
- TV3 đặt mốc quyết định trước chính review đó.

Báo cáo rà soát có bảng minh họa. Để tránh sai lặng lẽ, pipeline và `write_slice` nay dừng ngay khi gặp timestamp có
giờ (`drm.snapshot.assert_date_only`). Nếu sau này dùng bộ dữ liệu có giờ, nhóm cần thống nhất một cách biểu diễn
T_k trước.

## 4. Kết quả Validation sau khi ghép GĐ3 (`yelpzip`, LightGBM)

| Mức | AUC | AP | Precision@100 |
|---|---|---|---|
| B0 | 0.655 | 0.217 | 0.33 |
| B1 | 0.771 | 0.342 | 0.60 |
| B2 | 0.769 | 0.341 | 0.60 |
| B3 | 0.768 | 0.336 | 0.51 |

B3 đã dùng GCS chính thức của TV3 nhưng vẫn chưa vượt B1, khớp với ablation của TV4 và quét tham số của TV2.

**Lưu ý tích hợp:** ablation của TV4 (`reports/hien_stage3/`) và quét tham số của TV2 (`reports/tv2_stage3_yelpzip.md`)
được chạy trước khi ghép GCS chính thức, tức vẫn dùng GCS bản tham chiếu. TV4 có ghi rõ điều này. Hai phần đó nên
chạy lại trên `main` hiện tại trước khi chốt cấu hình ở GĐ4.

## Tái lập

```powershell
python scripts/make_scale_slices.py
python scripts/audit_snapshot_protocol.py                 # ~11 phút nếu đã có cache pipeline của yelpzip
python scripts/run_pipeline.py                            # ~8 phút khi tính lại toàn bộ đặc trưng
python -m pytest tests/test_tv1_stage3.py -v
```
