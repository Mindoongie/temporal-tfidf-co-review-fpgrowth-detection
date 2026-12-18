# Detecting Review Manipulation on a Large-Scale Labeled Yelp Review Dataset using Temporal Splits, TF-IDF, Pairwise Co-Review, and FP-Growth Group Mining

BTL Khai phá dữ liệu: phát hiện review và nhóm cấu kết thao túng đánh giá trên bộ dữ liệu
Yelp quy mô lớn có nhãn (YelpZip), dùng chia tách theo thời gian, TF-IDF, đặc trưng đồng
đánh giá theo cặp và khai phá nhóm bằng FP-Growth. Kế hoạch và phân công: [`chốt.md`](chốt.md).

## Cài đặt & kiểm thử

Yêu cầu Python >= 3.10 (các module chính) và Node.js >= 18 (module thời gian của TV4).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # toàn bộ test Python
npm test                          # test Node (node --test)
```

## Cấu trúc tổng hợp — Giai đoạn 1

### TV1 — Dữ liệu, schema & snapshot (nhánh `thaoanh`)

```
configs/default.yaml      cấu hình chung (seed, dataset, snapshot, tham số TV2)
src/drm/
  schema.py               hợp đồng dữ liệu: reviews, snapshots, groups*, features
  io.py                   read_table / write_table (Parquet mặc định, CSV dự phòng) + kiểm schema
  snapshot.py             cắt snapshot theo mốc thời gian + kiểm tra rò rỉ (compute_by_snapshot)
  raw_loaders.py          đọc raw Yelp (SQLite YelpChi / metadata+reviewContent / CSV)
  quality.py              báo cáo chất lượng dữ liệu
  mock.py                 sinh fixture test trong bộ nhớ (chỉ dùng cho test)
scripts/
  ingest_raw.py           raw -> data/interim/<dataset>/ + reports/data_quality_<dataset>.md
docs/                     tài liệu schema, snapshot, nguồn dữ liệu
data/{raw,interim}/       KHÔNG commit (đã .gitignore); fixtures test ở tests/fixtures/
```

Bắt đầu nhanh cho TV2–TV5 với dữ liệu thật:

```bash
python scripts/ingest_raw.py      # data/raw/yelpzip -> data/interim/yelpzip
```

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from drm.io import read_table
from drm.snapshot import compute_by_snapshot

reviews = read_table("data/interim/yelpzip", "reviews")

def my_features(snap):            # snap.observed: mọi review <= cutoff, KHÔNG có nhãn
    cnt = snap.observed.groupby("user_id").size()
    return pd.DataFrame({"review_id": snap.batch["review_id"].values,
                         "beh_user_n_reviews": snap.batch["user_id"].map(cnt).values})

feats = compute_by_snapshot(reviews, my_features, freq="W")   # tự kiểm tra rò rỉ
```

Các fixture nhỏ dùng cho kiểm thử tự động nằm ở `tests/fixtures/`; dữ liệu thật
được nạp từ `data/raw/yelpzip/` vào `data/interim/yelpzip/`.

### TV1 · GĐ2 — Pipeline một lệnh & kiểm rò rỉ tự động

```powershell
python scripts/run_pipeline.py                                    # YelpZip -> B0, B1, B2, B3 trên Validation
python scripts/run_pipeline.py --source interim --dataset yelpzip # chỉ định rõ dataset
```

- `src/drm/pipeline.py`: nạp + kiểm schema → split TV5 → stage B2/B3 → kiểm rò rỉ → B0/B1 TV5 → huấn luyện.
- `src/drm/leakcheck.py`: kiểm cấu trúc, bằng chứng nhóm, bất biến tương lai (cắt cụt dữ liệu), bất biến nhãn.
- `src/drm/stages/`: bản tham chiếu B2 (`pairs.py`), FP-Max trên giao dịch TV2 (`groups.py`),
  `fpg_` + `gcs_` chính thức của TV3 (`group_features.py` gọi `text_pipeline.lsh_similarity`), cầu nối Node cho
  TV4 (`temporal_bridge.py`).
- Cấu hình `configs/pipeline.yaml`; chi tiết và hợp đồng stage: [`docs/pipeline.md`](docs/pipeline.md).

### TV1 · GĐ3 — Tái lập, lát dữ liệu tăng dần & rà soát giao thức snapshot

```powershell
python scripts/make_scale_slices.py --zip "đường/dẫn/Yelp-Dataset.zip"   # data/interim/yelpnyc
python scripts/audit_snapshot_protocol.py     # rà soát yelpzip + yelpnyc, bất biến tương lai tại 6 mốc trên yelpzip
python scripts/run_pipeline.py --dataset yelpnyc   # pipeline trên một lát bất kỳ
```

- `src/drm/repro.py`: khóa cache gồm cả cấu hình được tham chiếu và mã nguồn stage; đối chiếu seed / tần suất
  snapshot / tỷ lệ chia giữa mọi file cấu hình; dấu vết lần chạy (`provenance` trong `run_summary.json`).
- `src/drm/slices.py`: dữ liệu chốt hai bộ, 67k (`yelpzip`, mọi kết quả mô hình) → YelpNYC 354k (`yelpnyc`, chỉ đo
  quy mô), bộ interim đầy đủ; YelpZip đầy đủ chỉ giải nén tạm để lọc NYC rồi xóa.
- `src/drm/protocol_audit.py`: mốc T_k của TV1/TV3/TV4/TV5 trùng nhau, bảng snapshot, ranh giới split, lưới
  `mined_through`; pipeline dừng nếu timestamp có giờ trong ngày (`drm.snapshot.assert_date_only`).
- Báo cáo: [`reports/tv1_stage3_slices.md`](reports/tv1_stage3_slices.md),
  [`reports/tv1_stage3_protocol_audit.md`](reports/tv1_stage3_protocol_audit.md);
  chi tiết: [`docs/tv1_giai_doan_3.md`](docs/tv1_giai_doan_3.md).

### TV2 — Định nghĩa giao dịch & khai phá tập phổ biến (nhánh `cuc`)

- `src/rmd/tv2/degree_eda.py`: thống kê phân phối bậc User–Product, user ít hoạt động, sản phẩm hot.
- `src/rmd/tv2/transactions.py`: dựng giao dịch `(product × cửa sổ 28 ngày)` cho FP-Growth.
- Tham số trong `configs/default.yaml` (mục `eda`, `mining`).
- Chi tiết: [`docs/tv2_transaction_definition.md`](docs/tv2_transaction_definition.md).

```python
import yaml
from rmd.tv2.degree_eda import run_degree_eda
from rmd.tv2.transactions import TxConfig, build_transactions

cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
eda = run_degree_eda(df, cfg["eda"]["low_activity_threshold"])
tx = build_transactions(df, TxConfig.from_dict(cfg["mining"]))
```

- **GĐ2:** `src/rmd/tv2/pairs.py` (đồng đánh giá theo cặp, B2), `src/rmd/tv2/mining.py` (tập đóng LCM / FP-Max có
  giới hạn thời gian, RAM, số tập); `scripts/tv2_stage2_run.py`; báo cáo
  [`reports/tv2_stage2_yelpzip.md`](reports/tv2_stage2_yelpzip.md), chi tiết
  [`docs/tv2_group_mining.md`](docs/tv2_group_mining.md).
- **GĐ3:** `scripts/tv2_stage3_sweep.py` (Coverage, B2 vs B3 theo lịch sử user, quét `min_support` / cửa sổ /
  trần giao dịch, chỉ Validation) → [`reports/tv2_stage3_yelpzip.md`](reports/tv2_stage3_yelpzip.md);
  `scripts/tv2_stage3_scale.py` (thời gian / Peak RSS của khai phá và B2 theo quy mô) →
  [`reports/tv2_stage3_scale.md`](reports/tv2_stage3_scale.md).

```powershell
python scripts/tv2_stage3_sweep.py
python scripts/tv2_stage3_scale.py
```

### TV3 — Tiền xử lý văn bản, EDA, TF-IDF, MinHash/LSH, Tinh chỉnh Validation & Error Analysis (nhánh `lanh`)

- **GĐ1:** `src/text_pipeline/preprocess.py` (UTC, song song `text_raw`/`text_clean`, giữ từ phủ định),
  `eda.py` (Train-only), `tfidf_features.py` (TF-IDF/n-gram fit Train-only).
  Cấu hình: `configs/text_stage1.json`; báo cáo: [`docs/lanh_giai_doan_1.md`](docs/lanh_giai_doan_1.md).
- **GĐ2–GĐ3:** `src/text_pipeline/lsh_similarity.py` (MinHash + Banded LSH + rescore chính xác Jaccard/Cosine & GCS nhân quả đã nối vào `src/drm/stages/group_features.py`),
  `lsh_audit.py` (kiểm định LSH vs Exact All-Pairs: Recall, Candidate FP, S-curve, Scaling),
  `text_tuning.py` (tinh chỉnh n-gram/biểu diễn văn bản trên Validation, giữ nguyên Test).
  Cấu hình: `configs/text_stage3.json`; kết quả: `reports/yelpzip_text_stage3/`; báo cáo: [`docs/lanh_giai_doan_3.md`](docs/lanh_giai_doan_3.md).
- **GĐ4:** `src/text_pipeline/error_analysis.py` (Error Analysis phần nội dung nhân quả trên tập Test cuối với ngưỡng khóa từ Validation, hỗ trợ cắm trực tiếp file dự đoán Test B3 của TV1),
  `scripts/run_tv3_stage4.py`, `scripts/tv3_stage4_figures.py`.
  Cấu hình: `configs/text_stage4.json`; kết quả & 3 biểu đồ: `reports/yelpzip_text_stage4/`; báo cáo cuối: [`docs/lanh_giai_doan_4.md`](docs/lanh_giai_doan_4.md).

```bash
python -m pytest tests/test_text_stage1.py tests/test_text_stage3.py tests/test_text_stage4.py -v
python scripts/run_tv3_stage3.py --config configs/text_stage3.json
python scripts/run_tv3_stage4.py --config configs/text_stage4.json
python scripts/tv3_stage4_figures.py
```

### TV4 — Thời gian, hành vi nhóm & GTW/GD/GETF (nhánh `hien`)

- `src/temporal.mjs`: chuẩn hóa thời gian, EDA ngày/tuần, đặc trưng hành vi cá nhân cho B1.
- `src/group-temporal.mjs`: burst cửa sổ quá khứ, GTW/GD/GETF, gộp nhóm về review, cờ thiếu bằng chứng nhóm.
- Cấu hình: `configs/temporal-stage2.json`; fixture test: `tests/fixtures/stage2_reviews.jsonl`.
- Chi tiết: [`docs/hien_giai_doan_1.md`](docs/hien_giai_doan_1.md),
  [`docs/hien_giai_doan_2.md`](docs/hien_giai_doan_2.md).

```powershell
npm test
```

- **GĐ3:** `scripts/hien_stage3.py` (ablation "chỉ giữ / bỏ từng trụ cột" trên Validation và Runtime / Peak RSS
  theo tiền tố thời gian 10% / 30% / 100%), `scripts/hien_stage3_report.py` (bảng + biểu đồ) →
  [`reports/hien_stage3/README.md`](reports/hien_stage3/README.md).

```powershell
foreach ($f in @('0.1','0.3','1')) { python scripts/hien_stage3.py --fraction $f }
python scripts/hien_stage3_report.py
```

Lưu ý: mốc `--cutoff 2024-01-15` chỉ là ví dụ; mốc chia tập chính thức do TV5 chốt.
Module không huấn luyện B1; TV5 ghép bảng feature với nội dung của TV3 bằng `review_id`.

### TV5 — Chia tập, metric, baseline B0/B1 & Synthetic Injection (nhánh `cheese`)

**Giai đoạn 1 — benchmark B0/B1**

- `config/config.yaml`: cấu hình split theo thời gian, snapshot `W`, đặc trưng B0/B1,
  `LogisticRegression` & `LightGBM`, thước đo.
- `src/data_loader.py`: tải dữ liệu chuẩn hóa schema
  (`review_id, user_id, product_id, rating, text, timestamp, label`).
- `src/temporal_split.py`: chia Train/Val/Test 70/15/15 theo thời gian, căn ranh giới snapshot,
  `verify_no_leakage`, xuất `split_assignments.csv`.
- `src/metrics.py`: AUC-ROC, Average Precision, F1 (chốt ngưỡng trên Validation), Precision@K, Recall@K.
- `src/features/b0_features.py`, `src/features/b1_features.py`: đặc trưng B0 (8 đặc trưng review)
  và B1 (B0 + TF-IDF + hành vi cá nhân + thống kê sản phẩm + thời gian, nhân quả theo snapshot).
- `src/models/baseline.py`, `scripts/run_baselines.py`: huấn luyện và chạy end-to-end trên Validation,
  giữ nguyên Test cuối.
- Chi tiết: [`docs/tv5_benchmark_protocol.md`](docs/tv5_benchmark_protocol.md).

**Giai đoạn 2 — Synthetic Collusion Injection + B2/B3 trên Validation**

- `src/synthetic_injection.py`: bơm nhóm `attack` / `promotion` / `control` vào Validation.
  Thành viên là tài khoản cũ có lịch sử thật, tham gia một phần sản phẩm, thời gian rải rác;
  control là đợt tăng review hợp lệ để đo false alarm.
- `scripts/run_synthetic_eval.py`: chạy pipeline TV1–TV4 để tính B2/B3, ghép B0–B3, huấn luyện
  LR/LightGBM, đánh giá review-level + phục hồi nhóm Jaccard 1–1 / Top-K / P–R thành viên.
- `configs/synthetic.yaml`: tham số injection, lưới `τ`, tiêu chí chốt ngưỡng, Top-K.
- Chi tiết: [`docs/tv5_synthetic_injection.md`](docs/tv5_synthetic_injection.md).

**Giai đoạn 3 — chốt τ & đánh giá Synthetic Injection trên Validation**

- `src/synthetic_injection.py`: `group_recovery_curve`, `select_tau`,
  `top_k_recovery_by_score`; ghép 1–1 bằng Hungarian assignment.
- `scripts/run_tv5_stage3.py`: đọc artifact GĐ2, quét `τ`, chốt ngưỡng và xuất
  `stage3_tau_curve.csv`, `stage3_summary.json`, `stage3_group_recovery.json`,
  `stage3_report.md`.
- Tiêu chí chốt: tối đa `micro_member_f1` với `Candidate Recall ≥ 0,50`; hòa thì
  ưu tiên recall cao hơn rồi τ lớn hơn.
- B4 tùy chọn: `src/models/novelty.py` + `scripts/run_tv5_b4.py` — Isolation Forest
  và LOF `novelty=True` fit không nhãn trên Train, chấm Validation, so sánh B3.
- Chi tiết & kết quả YelpZip: [`docs/tv5_giai_doan_3.md`](docs/tv5_giai_doan_3.md).

```bash
pytest tests/test_tv5_phase1.py tests/test_tv5_phase2.py \
  tests/test_tv5_phase3.py tests/test_tv5_phase3_script.py \
  tests/test_tv5_b4_novelty.py -v
python scripts/run_baselines.py
python scripts/run_baselines.py --config config/config_yelpzip.yaml  # dữ liệu thật yelpzip

# GĐ2: bơm synthetic + chạy B2/B3 trên Validation
python scripts/run_synthetic_eval.py --source interim --dataset yelpzip \
  --tv5-config config/config_yelpzip.yaml --model logistic_regression

# GĐ3: chốt τ + đánh giá phục hồi nhóm (dùng artifact GĐ2)
python scripts/run_tv5_stage3.py --run-dir outputs/synthetic/yelpzip

# B4 tùy chọn: Isolation Forest / LOF novelty
python scripts/run_tv5_b4.py --run-dir outputs/synthetic/yelpzip
```

## Tài liệu

- Dữ liệu & schema: [`docs/data.md`](docs/data.md), [`docs/schema.md`](docs/schema.md)
- Snapshot chống rò rỉ: [`docs/snapshot.md`](docs/snapshot.md)
- Pipeline một lệnh & kiểm rò rỉ tự động (TV1 GĐ2): [`docs/pipeline.md`](docs/pipeline.md)
- Tái lập, lát dữ liệu, rà soát giao thức (TV1 GĐ3): [`docs/tv1_giai_doan_3.md`](docs/tv1_giai_doan_3.md)
- TV2: [`docs/tv2_transaction_definition.md`](docs/tv2_transaction_definition.md),
  [`docs/tv2_group_mining.md`](docs/tv2_group_mining.md)
- TV3: [`docs/lanh_giai_doan_1.md`](docs/lanh_giai_doan_1.md),
  [`docs/lanh_giai_doan_3.md`](docs/lanh_giai_doan_3.md),
  [`docs/lanh_giai_doan_4.md`](docs/lanh_giai_doan_4.md)
- TV4: [`docs/hien_giai_doan_1.md`](docs/hien_giai_doan_1.md),
  [`docs/hien_giai_doan_2.md`](docs/hien_giai_doan_2.md)
- TV5: [`docs/tv5_benchmark_protocol.md`](docs/tv5_benchmark_protocol.md),
  [`docs/tv5_synthetic_injection.md`](docs/tv5_synthetic_injection.md),
  [`docs/tv5_giai_doan_3.md`](docs/tv5_giai_doan_3.md)

## Raw data

### Chạy phần Hiền trên YelpZip thật

Đặt CSV tại `data/raw/yelpzip/yelpzip_sub.csv`. Trên Windows, môi trường riêng
của dự án là `.venv`:

Phiên bản thư viện đã dùng được lưu ở `requirements-hien-lock.txt`. Khi tạo
lại môi trường: `python -m venv .venv`, rồi
`.venv/Scripts/python.exe -m pip install -r requirements-hien-lock.txt`.

```powershell
.venv/Scripts/python.exe scripts/ingest_raw.py
.venv/Scripts/python.exe scripts/run_hien_real.py
```

Đầu ra ở `outputs/hien_real/`: EDA Train, đặc trưng thời gian cá nhân và nhóm
cho Train/Validation, phiên bản nhóm, kiểm tra bất biến tương lai và biểu đồ.
Script không trích feature hay chấm Test. Nhóm dùng bản tham chiếu FP-Max
của TV1 theo cấu hình TV2; các ngưỡng thời gian chưa được tinh chỉnh.
Lệnh chạy thật dùng `--weekly` cho chỉ số nhóm và burst: chấm ở cuối tuần,
khớp giao thức snapshot của nhóm. Bảng B1 cá nhân giữ lịch sử trước ngày
review (đặc trưng bảo thủ, vẫn hợp lệ tại cuối tuần). CLI mặc định giữ chế độ
trước ngày review để tương thích; pipeline chung đã bật `stages.temporal.weekly: true`.

Xem [`docs/data.md`](docs/data.md). Đặt file vào `data/raw/yelpzip/` (hoặc chạy `python scripts/make_sub_from_zip.py`) rồi chạy `python scripts/ingest_raw.py`.
