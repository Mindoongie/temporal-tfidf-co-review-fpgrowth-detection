# Khai phá review bị bộ lọc Yelp ẩn (YelpNYC / YelpZip)

Bài tập lớn môn Khai phá dữ liệu, nhóm 5 người.

> **Câu hỏi:** Những review bị bộ lọc Yelp ẩn đi khác review bình thường ở điểm nào, nhìn từ năm góc khai phá: hành vi,
> văn bản, luật kết hợp và tập phổ biến, bất thường theo thời gian, và quan hệ user–nhà hàng? Ghép các góc đó lại có
> đoán tốt hơn không?

**Trả lời ngắn:** review bị ẩn chủ yếu là của tài khoản mới và viết ngắn hơn, và review 1 sao có tỷ lệ bị ẩn cao nhất. Ghép hành vi với văn bản đoán tốt hơn hẳn chỉ
dùng hành vi. Ba góc còn lại cho phát hiện riêng nhưng không làm mô hình chính (LightGBM) tốt hơn một cách ổn định. Mô hình tốt nhất vẫn
chưa đủ để thay bộ lọc.

Nhãn là quyết định của bộ lọc tự động của Yelp. Không ai xác nhận review nào thật sự giả.

## Kết quả

Mô hình chính là LightGBM dùng hành vi và văn bản (M2), chốt trên Validation trước khi mở Test. AP của cách đoán bừa bằng đúng tỷ lệ bị
lọc, nên phải đọc hai cột này cùng nhau.

| Tập | Review | Tỷ lệ bị lọc | Chỉ hành vi (M1): AP | **Hành vi + văn bản (M2): AP** | Cả năm nhánh (M5): AP | M2: AUC |
|---|---|---|---|---|---|---|
| Validation NYC | 54.786 | 9,6% | 0,188 | **0,240** | 0,240 | 0,757 |
| **Test NYC** (kết quả chính) | 52.307 | 10,0% | 0,182 | **0,251** | 0,256 | 0,752 |
| Ngoài NYC (kiểm tra thêm) | 254.095 | 17,3% | 0,385 | **0,428** | 0,429 | 0,804 |

Trên Test NYC, trong 500 review bị M2 nghi nhất có 46% đúng là bị lọc. AP ngoài NYC cao hơn chủ yếu vì vùng này có nhiều review bị lọc
hơn, không có nghĩa mô hình giỏi hơn ở đó.

| Nhánh | Phát hiện chính (Train/Validation NYC) | Có giúp mô hình không | Báo cáo |
|---|---|---|---|
| **P1** Hành vi | Độ mới của tài khoản là tín hiệu mạnh nhất. Bộ lọc gần như phán theo tài khoản: 98,9% user có từ 2 review trở lên có mọi review cùng nhãn | Baseline | [behavior.md](reports/behavior.md) |
| **P2** Văn bản | Review dài mà trùng với review của user khác bị lọc 72%, nhưng rất hiếm. Review bị ẩn ngắn hơn (86 so với 129 từ) | **Có**, ở cả hai mô hình và cả ba tập | [text.md](reports/text.md) |
| **P3** Luật kết hợp, tập phổ biến | "1 sao + user mới + nhà hàng ít review" bị lọc 48% trên Train, 30% trên Validation. Nhóm user hay review cùng nhau bị lọc nhiều gần gấp ba user cùng mức hoạt động | Không | [patterns.md](reports/patterns.md) |
| **P4** Bất thường, thời gian | Đợt tăng review rất mạnh có tỷ lệ bị lọc cao hơn, chủ yếu do user mới. Phương pháp không nhãn thua xa hành vi (AP cao nhất 0,119) | Chỉ giúp Logistic Regression một chút | [anomaly.md](reports/anomaly.md) |
| **P5** Quan hệ user–nhà hàng | Tìm lại 59/64 nhóm giả lập (cách của P3: 3/64), nhưng báo nhầm nhiều khi khách hợp lệ cùng chấm 5 sao | Không | [tìm lại nhóm](reports/restaurant_group_recovery.md), [xếp hạng nhóm](reports/restaurant_group_ranking.md) |

Phần ghép và chấm cuối: [so sánh M1–M5](reports/models.md), [Test NYC](reports/test.md), [vùng ngoài NYC](reports/other_region.md).
Bảng số liệu đầy đủ nằm ở `results/`.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/plan.md](docs/plan.md) | Kế hoạch đã chốt: câu hỏi, dữ liệu, pipeline 6 bước, cách đánh giá |
| [docs/data.md](docs/data.md) | Nguồn, nhãn, các bộ, cách chia tập, mã băm, cách đọc |
| [docs/schema.md](docs/schema.md) | Các bảng và quy ước tên cột |
| [docs/snapshot.md](docs/snapshot.md) | Quy tắc chỉ dùng dữ liệu tới hết tuần, cách viết test chống rò rỉ |
| [docs/ui.md](docs/ui.md) | Giao diện: đặc tả từng trang, lộ trình |
| [docs/restaurant_graph_features.md](docs/restaurant_graph_features.md) | Cách tính đặc trưng đồ thị và điểm xếp hạng nhóm của P5 |
| [reports/data_quality_yelpnyc.md](reports/data_quality_yelpnyc.md) | Kiểm tra chất lượng dữ liệu |

## Cài đặt

Cần Python >= 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Giao diện

Bấm đúp [frontend/web/index.html](frontend/web/index.html) để mở bằng trình duyệt. Không cần cài gì, không cần mạng, `data/` hay `outputs/`.

Bảy trang kết quả: Tổng quan, một trang cho mỗi góc P1–P5, và Mô hình. Phím ← → để chuyển trang. Số liệu lấy từ `results/`; khi các bảng đó đổi thì chạy lại:

```bash
python frontend/build.py
```

Hai trang tra cứu (từng review, từng nhà hàng), ma trận nhóm ở P5 và ghép điều kiện tự do ở P3 cần thêm gói dữ liệu trong `outputs/ui/`. Gói có nguyên văn review nên không được commit.
Tạo gói cần đặc trưng đã tính và `outputs/models/lightgbm_m2.joblib` ([docs/ui.md](docs/ui.md), mục 3). Thiếu gói thì các trang khác vẫn chạy bình thường:

```bash
python scripts/make_ui_data.py
```

### Demo: Thử viết review

Người xem tự nhập review, chọn người viết, rồi xem mô hình có nghi review đó bị bộ lọc Yelp ẩn hay không và vì sao, chia theo năm nhánh P1–P5.
Trang này chạy mô hình trên máy nên phải mở bằng lệnh, từ thư mục gốc của dự án.

**Chuẩn bị một lần**, cần đặc trưng và mô hình như trên. Máy đã có `outputs/demo/` thì bỏ qua:

```bash
python scripts/make_demo.py
```

**Cách 1: demo trên máy này**, không cần mạng. Trình duyệt tự mở, giữ cửa sổ lệnh trong lúc demo, dừng bằng Ctrl+C:

```bash
python scripts/run_demo.py                # cổng 8000 bận thì thêm --port 8001
```

**Cách 2: mở link tạm thời cho người khác thử.** Máy phải bật, có mạng và không Sleep. Cài một lần: `winget install --id Cloudflare.cloudflared`, rồi mở lại cửa sổ lệnh.

```bash
python scripts/run_demo.py --public                  # cửa sổ thứ nhất
cloudflared tunnel --url http://127.0.0.1:8000       # cửa sổ thứ hai, in ra link https://....trycloudflare.com
```

Chế độ `--public` chặn nguyên văn review, nên hai trang tra cứu báo chưa có dữ liệu. Chạy lại `cloudflared` thì link đổi. Nhấn Ctrl+C ở cả hai cửa sổ để đóng link.
Chi tiết ở [docs/ui.md](docs/ui.md), mục 4.6.

### Chụp màn hình

Trước khi chụp màn hình cho slide và báo cáo, bật **Chế độ chụp ảnh** trên menu để mọi review chỉ còn trích đoạn 12 từ.

## Dữ liệu

| Vai trò | Bộ | Thư mục |
|---|---|---|
| Bộ chính | YelpNYC: 354.363 review, 158.982 user, 914 nhà hàng, 10,27% bị lọc, 2004-10-20 → 2015-01-07 | `data/interim/yelpnyc/` |
| Kiểm tra thêm | Phần YelpZip ngoài NYC: 254.095 review, 4.130 nhà hàng, 17,3% bị lọc | `data/interim/yelpzip_other/` |
| Phát triển | 80 nhà hàng NYC chọn ngẫu nhiên, chỉ Train + Validation: 34.841 review | `data/interim/yelpnyc_dev/` |

`data/` không được commit. P1 gửi riêng thư mục `data/interim/` (khoảng 700 MB gồm cả đặc trưng, khoảng 255 MB nếu chỉ lấy
`reviews`, `snapshots` và `split`). Có file zip gốc thì tự tạo lại được cả ba bộ.

Nguồn là một bản phân phối lại của YelpZip / YelpNYC (Rayana & Akoglu, 2015), không phải bản chính thức và không phải YelpChi. Mã băm và
phần còn thiếu (nơi tải, ngày tải) ghi ở [docs/data.md](docs/data.md).

## Chạy lại từ đầu

```bash
# Bước 1 và 2: dữ liệu (cần ~1 GB trống, file giải nén tạm tự xóa)
python scripts/make_yelpnyc.py --zip "đường/dẫn/Yelp-Dataset.zip"
python scripts/make_split.py

# Bước 3: đặc trưng
python scripts/make_features.py behavior
python scripts/make_features.py text                      # khoảng 10 phút
python scripts/make_features.py patterns                  # kèm 4 bảng nhóm, khoảng 1,5 phút
python scripts/make_features.py anomaly                   # khoảng 4 phút
python scripts/make_graph_features.py --dataset yelpnyc

# Bước 4: phân tích riêng từng nhánh
python scripts/analyze_behavior.py                        # results/behavior_*.csv
python scripts/analyze_text.py                            # results/text_*.csv
python scripts/analyze_patterns.py                        # results/patterns_*.csv
python scripts/analyze_anomaly.py                         # results/anomaly_*.csv, reports/figures/
python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3   # outputs/graph_recovery/, khoảng 5 phút
python scripts/rank_restaurant_groups.py --dataset yelpnyc --workers 2    # outputs/graph_ranking/

# Bước 5: so sánh M1–M5 trên Validation, rồi lưu mô hình chính
python scripts/compare_models.py                          # results/models_*.csv
python scripts/save_final_model.py                        # outputs/models/lightgbm_m2.joblib
```

**Bước 6 đã chạy một lần trên mỗi bộ và không chạy lại.** `evaluate_test.py` và `evaluate_other_region.py` từ chối chấm lần hai khi đã có
điểm trong `outputs/`; `--reuse` chỉ lập lại bảng từ điểm đó. Vùng ngoài NYC cần đặc trưng riêng, các lệnh ghi ở đầu
`scripts/evaluate_other_region.py`.

## Mã nguồn

| Thư mục | Nhánh | Nội dung |
|---|---|---|
| `src/data/` | P1, dùng chung | Đọc dữ liệu (`dataset.py`), schema, chia tập, mốc tuần, kiểm rò rỉ |
| `src/behavior/` | P1 | Đặc trưng hành vi và số sao |
| `src/text/` | P2 | Làm sạch văn bản, phong cách, TF-IDF + SVD, review gần trùng |
| `src/patterns/` | P3 | Thuộc tính rời rạc, tổ hợp phổ biến, luật kết hợp, nhóm user theo tuần |
| `src/anomaly/` | P4 | Đột biến theo thời gian, Isolation Forest, LOF |
| `src/graph/` | P5 | Đặc trưng đồ thị nhà hàng, tìm và chấm điểm nhóm |
| `src/eval/` | Dùng chung | Metric, bootstrap, LR/LightGBM, nhóm giả lập |
| `frontend/` | Dùng chung | Giao diện: trang web tĩnh trong `web/`, `build.py` xuất số từ `results/` |
| `scripts/` | | Lệnh chạy từng bước |
| `configs/` | | `default.yaml` (chia tập, tham số P3), `synthetic.yaml` (nhóm giả lập của P5) |
| `results/`, `reports/` | | Bảng số liệu và báo cáo, được commit |

## Nguyên tắc

1. Đặc trưng của một review chỉ tính từ dữ liệu tới hết tuần của review đó.
2. Không dùng nhãn để tạo đặc trưng. Nhãn chỉ dùng để train và đối chiếu trên Train/Validation.
3. Chia tập theo thời gian 70/15/15. Test NYC và vùng ngoài NYC chỉ chấm một lần.
4. Metric chính là AP, kèm AUC và khoảng tin cậy. F1 dùng ngưỡng chọn trên Validation.
5. Báo cáo mọi kết quả đã định trước, kể cả kết quả âm tính.
6. Viết "bị bộ lọc Yelp ẩn", không viết "review giả".
7. Code viết bằng Python, riêng giao diện dùng HTML, CSS và JavaScript thuần, không Node.js. Không commit gì trong `data/` và `outputs/`.
