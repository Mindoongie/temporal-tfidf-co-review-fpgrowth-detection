# Giao diện: kế hoạch, đặc tả và lộ trình

Trạng thái: **đã xong code U1 và U2** (bảy trang chỉ cần `results/`), chờ P1–P5 soát nội dung. U3 và U4 chưa làm. Bám theo [plan.md](plan.md) và `results/` tại commit `98eb2ca`, khi cả 6 bước đã xong.

## 1. Giao diện để làm gì

Một ứng dụng chạy trên máy cá nhân, dùng khi bảo vệ đề tài và khi nhóm đọc lại kết quả. Người xem cần trả lời được ba câu:

1. Review bị bộ lọc Yelp ẩn khác review được hiển thị ở điểm nào, theo từng góc P1–P5?
2. Góc nào giúp đoán tốt hơn, góc nào không, và kết quả có giữ được trên Test NYC và ngoài NYC không?
3. Với một review hay một nhà hàng cụ thể, các con số đó trông ra sao?

**Không làm:**

- **Không có ô "dán review vào để kiểm tra thật giả".** Mô hình cần lịch sử của user và nhà hàng, mà văn bản dán vào không có.
  Ô đó cũng khiến người xem hiểu nhầm nhãn là "giả/thật".
- Không đưa lên mạng: ứng dụng hiện nguyên văn review, còn `data/` không được phát tán.
- Không có đăng nhập, không sửa dữ liệu, không train mô hình trong ứng dụng.

## 2. Các quyết định chính

| Vấn đề | Chọn | Lý do |
|---|---|---|
| Công cụ | **Streamlit**, biểu đồ bằng Altair (đi kèm Streamlit) | Quy tắc dự án chỉ cho viết Python. React hay Next.js cần Node.js nên bị loại |
| Nguồn số liệu | Trang phân tích đọc thẳng `results/*.csv` | Số trên màn hình luôn khớp báo cáo. Clone repo về là chạy được, không cần `data/` |
| Trang tra cứu | Đọc một gói dữ liệu dựng sẵn trong `outputs/ui/` | Đọc bộ chính mất khoảng 12 giây và 350 MB RAM, nhãn thêm 9 giây, quá chậm để làm lúc mở trang |
| Test NYC và ngoài NYC | Chỉ hiện số tổng hợp từ `results/test_*` và `other_region_*`. Không có review nào của hai tập này trong gói dữ liệu | Hai tập đã chấm xong một lần. Xem từng ca sai trên Test dễ dẫn tới chỉnh mô hình theo Test |
| Quyền riêng tư | Luôn che mã user. Nguyên văn review chỉ hiện khi demo trực tiếp, ảnh chụp dùng trích đoạn | Slide, báo cáo và ảnh chụp dễ bị chuyển tiếp. Xem mục 5 |
| Mô hình ở trang tra cứu | **LightGBM M2 (P1+P2)**, nạp từ `outputs/models/lightgbm_m2.joblib` cùng ngưỡng đã chốt | Là mô hình chính của đề tài. Không train lại trong phần giao diện |

## 3. Luồng dữ liệu

```
results/*.csv  (đã commit) ────────────────────────────► Tổng quan, P1–P5, Kết quả mô hình

data/interim/yelpnyc/reviews + split ──┐
feat_behavior, feat_text, feat_anomaly ┤ scripts/make_ui_data.py
near_duplicate_pairs_yelpnyc.parquet ──┤   1. chỉ lấy Train và Validation
outputs/models/lightgbm_m2.joblib ─────┘   2. chấm Validation bằng mô hình đã lưu
                                           3. kiểm tra, rồi mới ghi
                                                   │
                                                   ▼
                                           outputs/ui/*.parquet ──► Tra cứu review, Tra cứu nhà hàng,
                                           (không commit)           Tự ghép điều kiện, Ma trận nhóm
```

```
frontend/
  main.py             khung, menu, dòng nhắc ý nghĩa nhãn
  data.py             nơi duy nhất đọc file: results/ (U3 thêm outputs/ui/), có cache
  charts.py           các biểu đồ dùng chung, bảng màu; nhớ sẵn biểu đồ đã dựng
  layout.py           khuôn trang: câu hỏi, câu trả lời, biểu đồ kèm bảng số, giới hạn, nút sang trang kế
  style.css           phần theme của Streamlit không đặt được
  text.py             định dạng số kiểu Việt, câu chữ dùng lại
  views/              overview, models, behavior, text, patterns, anomaly, graph; U4 thêm review, restaurant
  .streamlit/config.toml
tests/test_frontend.py
scripts/make_ui_data.py, tests/test_ui_data.py      (U3)
```

- Đặt tên thư mục là `views/`, không phải `pages/`, vì Streamlit tự biến `pages/` thành menu riêng.
- `main.py` phải tự thêm gốc repo vào `sys.path`, giống `scripts/_bootstrap.py`, thì mới `import src...` được.
- `config.toml` đặt `server.address = "localhost"` để máy khác trong mạng không mở được, và `gatherUsageStats = false`.

### Gói dữ liệu `outputs/ui/`

Mọi bảng chỉ có Train và Validation (302.056 review, 881 nhà hàng).

| File | Mỗi dòng | Cột |
|---|---|---|
| `reviews` | một review | `review_id, user_key, product_id, timestamp, snapshot_id, split, rating, label`, `beh_n_reviews, beh_days_since_first, prd_rating_dev, txt_n_words, txt_dup_max_sim`, `score, score_pct, flagged` (ba cột cuối chỉ có ở Validation) |
| `texts` | một review | `review_id, product_id, text`. Sắp theo `product_id` để chỉ đọc phần cần |
| `contrib` | một review Validation | đóng góp vào điểm của từng cột P1, phong cách, gần trùng. 100 cột SVD cộng thành một cột "nội dung" |
| `items` | một review | 11 thuộc tính của P3 (dạng category), `user_key, split, label` |
| `product_week` | nhà hàng × tuần | số review, số bị ẩn, sao trung bình, `tmp_prd_burst_z_7d`, `tmp_prd_burst_z_30d`, hai cờ đột biến |
| `pairs` | một cặp gần trùng | hai `review_id`, độ giống. Bỏ cặp có một đầu thuộc Test |
| `alerts`, `alert_edges` | cảnh báo P5; cạnh user–nhà hàng của nó | `alert_id, snapshot_id, size, n_products, density, recurring`; `alert_id, user_key, product_id, rating, timestamp` |
| `manifest.json` | | commit, ngày tạo, số dòng, AP tính lại |

`user_key` là số ngẫu nhiên thay cho `user_id`, chỉ để nối bảng và lấy mẫu theo user. Phải xáo ngẫu nhiên, không đánh số theo thứ tự
`user_id`, vì thứ tự đó chứa thông tin về nhãn (`docs/data.md`). Gói dữ liệu không có `user_id`.

**Lấy từ code có sẵn:** `load_reviews`, `load_labels`, `load_features(branches=("behavior", "text", "anomaly"))`, `predict_baseline`,
`review_items`, `weekly_windows`, `directional_groups`. Đóng góp từng cột lấy bằng `pred_contrib=True` của LightGBM, không cần thêm thư viện.

**Script dừng và không ghi gì khi:**

- còn bất kỳ `review_id` nào thuộc Test, hoặc còn cột `user_id`, trong một bảng;
- AP Validation khác dòng LightGBM M2 của `results/models_comparison.csv` (0,2404) quá 0,0005, hoặc precision và recall ở ngưỡng đã chốt khác
  `results/models_operating_point.csv` (0,2243 và 0,4748) quá mức đó;
- số cảnh báo P5 khác 9, hoặc danh sách khác `results/graph_recovery_restaurant_alerts.csv`;
- tổng đóng góp của một review không khớp điểm thô của mô hình.

**Lấy file đầu vào ở đâu.** Máy làm giao diện hiện chỉ có `reviews`, `split`, `snapshots`, chưa có đặc trưng và mô hình. Cách nhanh nhất là xin
người đã chạy bước 5 và 6 năm file: `feat_behavior`, `feat_text`, `feat_anomaly` (vào `data/interim/yelpnyc/`),
`near_duplicate_pairs_yelpnyc.parquet` (vào `outputs/`) và `lightgbm_m2.joblib` (vào `outputs/models/`). Tự tạo thì phải chạy bước 3 cho cả năm nhánh,
rồi `compare_models.py` và `save_final_model.py`.

> **Không chạy `evaluate_test.py` và `evaluate_other_region.py` trên máy làm giao diện.** Hai script chỉ từ chối chấm lần hai khi thấy file điểm trong
> `outputs/`. Máy này không có file đó nên khóa không có tác dụng, chạy là chấm Test lần nữa. Giao diện chỉ cần bảng trong `results/`.

## 4. Đặc tả từng trang

Mỗi trang phân tích đi theo một khuôn: **câu hỏi → câu trả lời một câu → biểu đồ chính → bảng chi tiết → giới hạn.** Câu trả lời
lấy từ báo cáo trong `reports/`, không để ứng dụng tự sinh.

### 4.1 Tổng quan

- Câu hỏi chung của đề tài và ý nghĩa của nhãn.
- **Câu trả lời ngắn:** review bị ẩn chủ yếu là của tài khoản mới và viết ngắn hơn. Ghép văn bản vào hành vi đoán tốt hơn hẳn, ba góc còn lại
  không làm mô hình chính tốt hơn một cách ổn định. Mô hình tốt nhất vẫn chưa đủ để thay bộ lọc.
- **Kết quả chính trên Test NYC:** M2 đạt AP 0,251 (đoán bừa 0,100); trong 500 review bị nghi nhất, 46% đúng là bị ẩn.
  Con số 46% là hình chủ đạo của trang: hai lưới 100 chấm, một bên lấy theo mô hình, một bên lấy ngẫu nhiên (10%).
- Dải thời gian Train / Validation / Test, và cỡ dữ liệu: 354.363 review, 914 nhà hàng.
- Năm dòng P1–P5, mỗi dòng một phát hiện, một ô "có giúp mô hình không" và liên kết tới trang:

| Nhánh | Phát hiện (Train/Validation) | Giúp mô hình không |
|---|---|---|
| P1 | Độ mới của tài khoản là tín hiệu mạnh nhất | Baseline |
| P2 | Review dài mà trùng của user khác bị ẩn 71,7%, nhưng rất hiếm. Review bị ẩn ngắn hơn (86 so với 129 từ) | **Có**, cả hai mô hình, cả ba tập |
| P3 | "1 sao + user 1 review + nhà hàng tới 50 review" bị ẩn 47,5% trên Train, 30,3% trên Validation | Không |
| P4 | Đợt đột biến bị ẩn nhiều hơn một chút (13,35% so với 9,44%). Phương pháp không nhãn đoán kém: AP cao nhất 0,119 | Chỉ giúp LR một chút |
| P5 | Tìm lại 59/64 nhóm giả lập. Vẫn báo nhầm 14/16 đợt khách hợp lệ cùng chấm 5 sao | Không |

### 4.2 Năm trang phân tích P1–P5

| Trang | Biểu đồ chính | Phần phụ | File `results/` |
|---|---|---|---|
| **P1 Hành vi** | Bảng nhiệt tỷ lệ bị ẩn: số review của user × số sao | AP theo nhóm user; độ quan trọng đặc trưng; AUC theo quý | `behavior_filter_rate`, `_segments`, `_importance`, `_drift` |
| **P2 Văn bản** | Tỷ lệ bị ẩn theo độ giống, Train cạnh Validation | Tách theo độ dài; từ ngữ hai phía; bốn kiểu đúng/sai của mô hình | `text_duplicate_rate`, `_duplicate_by_length`, `_terms`, `_errors`, `_style` |
| **P3 Luật và nhóm** | Bảng luật lọc được theo số điều kiện, lift, số review; mỗi luật nối confidence Train với Validation | Tỷ lệ theo năm; trong nhóm so với user **cùng mức hoạt động** | `patterns_rules_filtered`, `_rules_by_year`, `_group_rate`, `_group_rate_by_activity` |
| **P4 Đột biến** | Tỷ lệ bị ẩn trong và ngoài đợt, theo số review của user | Kéo ngưỡng z, hiện số review và tỷ lệ **khi bỏ nhà hàng góp nhiều nhất**; 20 đợt lớn, bấm để sang trang nhà hàng | `anomaly_burst_by_user`, `_burst_thresholds`, `_burst_episodes` |
| **P5 Quan hệ** | Nhóm tìm lại được và báo nhầm theo phương pháp | Đổi kịch bản đối chứng (thường / 5 sao / 5 sao kéo dài); 9 cảnh báo trên dữ liệu gốc | `graph_recovery_summary`, `graph_ranking_summary`, `graph_recovery_restaurant_alerts` |

Hai phần tương tác cần gói dữ liệu:

- **P3, tự ghép điều kiện.** Chọn giá trị cho tối đa 5 trong 11 thuộc tính, xem số review khớp và tỷ lệ bị ẩn **trên Train**, khoảng tin cậy
  lấy mẫu theo user. Số Validation chỉ hiện khi tổ hợp trùng một trong 443 luật đã có trong `patterns_rules_filtered.csv`.
  Dưới 100 review thì ghi "quá ít để kết luận" thay cho tỷ lệ. Luôn kèm dòng: "Để khám phá, không dùng để chọn luật hay tham số".
- **P5, ma trận nhóm.** Chọn một cảnh báo, hiện bảng user × nhà hàng, ô có review thì ghi số sao. Nhóm chỉ có 4–18 user và 3–4 nhà hàng nên
  ma trận dễ đọc hơn sơ đồ mạng. Ghi rõ: "Chỉ là trường hợp nên xem, không có bằng chứng bơm review".

### 4.3 Kết quả mô hình

Trang quan trọng nhất khi bảo vệ. Mặc định hiện LightGBM, đổi sang LR được. Bốn phần, theo thứ tự:

| Phần | Biểu đồ | File `results/` |
|---|---|---|
| **1. Kết quả có giữ được không** | Ba ô cạnh nhau: Validation NYC, **Test NYC**, ngoài NYC. Mỗi ô là AP của M1–M5 kèm khoảng tin cậy và vạch đoán bừa riêng (0,096 / 0,100 / 0,173). M2 được làm nổi | `models_comparison`, `test_comparison`, `other_region_comparison` |
| **2. Nhánh nào đóng góp** | Chênh AP kèm khoảng tin cậy và vạch 0. Chọn phép thử: thêm dần M1→M5 (có cả ba tập), bỏ từng nhánh, P1 + từng nhánh, P1+P2 + từng nhánh (chỉ có Validation) | như trên |
| **3. Dùng để lọc thì sao** | Precision trong 500, 1.000, 5.000 review bị nghi nhất, cạnh tỷ lệ bị ẩn chung. Kèm tỷ lệ gắn cờ, precision, recall ở ngưỡng đã chốt | `models_operating_point`, `test_operating_point`, `other_region_operating_point` |
| **4. Mạnh yếu ở đâu** | AP và AUC theo số review của user, Validation cạnh Test. Bảng dao động theo 4 seed | `models_segments`, `test_segments`, `other_region_segments`, `models_seeds` |

Câu phải có trên trang:

- "AP ngoài NYC cao hơn chủ yếu vì vùng này có nhiều review bị ẩn hơn, không có nghĩa mô hình giỏi hơn." Không nối ba ô bằng đường hay xếp hạng chúng.
- "M4 có AP cao nhất trên Test (0,257), nhưng mô hình chính vẫn là M2 vì đã chốt trước khi mở Test."
- "Ở user từ 10 review, AP của M2 giảm từ 0,513 (Validation) xuống 0,148 (Test)." Đây là kết quả xấu nên phải thấy ngay, không nằm trong phần thu gọn.
- "Khoảng 77% review bị M2 gắn cờ trên Test thực ra được Yelp hiển thị."

Không có thanh kéo ngưỡng của mô hình: ngưỡng đã chốt từ Validation, kéo thử trên Test là dò lại.

`data.py` phải đưa các bảng về cùng một dạng trước khi vẽ:

- Ba bộ bảng `models_`, `test_`, `other_region_` ghi cột khác nhau: precision là `precision_at_best_threshold` hay `precision_binary`; ngoài NYC có thêm
  cột `subset`, mặc định lấy "toàn bộ vùng".
- **Cột `dap` có mốc khác nhau.** Ở bảng P1–P4 (`*_models.csv`) là chênh so với P1. Ở M1–M5 là chênh so với bậc trước, và chỉ `models_comparison.csv`
  ghi mốc đó trong cột `compared_to`. Biểu đồ phải ghi rõ mốc.
- Tên mô hình ở trang P1–P4 khác nhau: "LightGBM đủ P1" ở P1 và P4, còn P2 và P3 ghi "P1" kèm cột `algorithm`. P4 dùng cột `kind`.
- Dòng "luật mạnh nhất" trong `patterns_models.csv` ghi `algorithm = LightGBM` dù không phải mô hình, phải tách riêng.
- Các khoảng như "dưới 0,5" đang xếp theo bảng chữ cái, phải khai báo thứ tự.

### 4.4 Tra cứu review

```
┌ Lọc: nhà hàng ▾  số sao ▾  user có ▾  kết quả ▾ [bắt đúng | báo nhầm | bỏ sót | đúng, để yên]  [Lấy ngẫu nhiên] ┐
├───────────────────────────────┬─────────────────────────────────────────────────────────────────────┤
│ Danh sách (20 dòng/trang)     │ ★☆☆☆☆  12/05/2014 · nhà hàng 3962 · user có 1 review               │
│  hạng · sao · ngày · trích    │ "Nguyên văn review ..."                                             │
│                               │ Bộ lọc Yelp: BỊ ẨN      Mô hình: GẮN CỜ, hơn 97% review Validation  │
│                               │ ─ Vì sao mô hình xếp như vậy: 8 yếu tố lớn nhất, thanh hai chiều    │
│                               │ ─ Review gần trùng: văn bản cạnh nhau, độ giống, ngày               │
│                               │ ─ Lịch sử user: các review theo thời gian                           │
└───────────────────────────────┴─────────────────────────────────────────────────────────────────────┘
        (số trong khung là ví dụ bố cục)
```

- Mặc định chỉ hiện Validation, vì mô hình đã học từ Train nên điểm trên Train không trung thực.
- **Hiện thứ hạng, không hiện phần trăm xác suất.** Mô hình dùng `class_weight=balanced` nên điểm không phải xác suất.
- **"Gắn cờ" là điểm từ ngưỡng đã chốt trở lên** (0,6907, lưu trong file mô hình), khoảng 11.100 review Validation. Bốn kiểu kết quả chia theo ngưỡng này.
  Bảng `text_errors.csv` ở trang P2 dùng cách chia khác (5.251 review điểm cao nhất), nên phải ghi chú để không ai so hai con số với nhau.
- Lịch sử user và cặp gần trùng có vạch ngăn ở cuối tuần của review. Phần sau vạch in mờ, ghi "đăng sau, mô hình không thấy".
- Chú thích ở thanh "vì sao": đây là lý do **của mô hình**, không phải lý do của Yelp.

### 4.5 Tra cứu nhà hàng

- Chọn mã nhà hàng, hoặc bắt đầu từ danh sách đợt đột biến và cảnh báo P5.
- Hai biểu đồ xếp chồng, chung trục thời gian: số review mỗi tuần (tách bị ẩn và hiển thị), và điểm z đột biến 7/30 ngày. Tuần có đột biến
  được tô nền. Không gộp hai thang đo vào một trục.
- Kéo chọn khoảng thời gian thì danh sách review bên dưới lọc theo.
- Bộ dữ liệu chỉ có mã, không có tên nhà hàng. Không gọi nhà hàng nào là "gian lận".

## 5. Quy tắc hiển thị

- **Bố cục:** một cột, tối giản. Mỗi trang mở bằng câu hỏi và câu trả lời, rồi mới tới bằng chứng. Dòng chữ giới hạn `78ch`, tiêu đề đi đúng cấp h1, h2.
- **Mạch trang:** Tổng quan → P1 → P2 → P3 → P4 → P5 → Kết quả mô hình. Menu xếp theo thứ tự này và cuối mỗi trang có nút sang trang kế, nên khi bảo vệ
  chỉ cần đi thẳng.
- **Nút, khung, menu dùng màu trung tính** (xanh đen `#1e3a5f` và xám), để cam, xanh dương và tím chỉ còn nghĩa của dữ liệu.
- **Chuyển động:** chỉ hình 100 chấm ở Tổng quan, dưới 1 giây, và tắt khi máy đặt giảm chuyển động.
- **Nguồn tham khảo thiết kế:** taste-skill, ui-ux-pro-max, shadcn/ui, Magic UI, React Bits, scroll-world. Chỉ lấy nguyên tắc và ý tưởng, viết lại bằng Python
  và CSS; không cài React hay Node.js, không chép mã.
- **Câu chữ:** "bị bộ lọc Yelp ẩn" và "được hiển thị". Cấm "review giả", "spam", "gian lận", "YelpChi". Cuối mọi trang có dòng: "Nhãn là quyết định
  của bộ lọc Yelp, không ai xác nhận review nào thật sự giả".
- **Màu có nghĩa cố định:** cam `#f47230` là bị ẩn, xanh `#257de0` là hiển thị, tím `#6a4ce2` là kết quả mô hình. LR là chấm rỗng, LightGBM là chấm đặc.
  Không gán màu riêng cho P1–P5. Cam hơi nhạt trên nền trắng nên luôn có chữ đi kèm. Bản đầu chỉ làm nền sáng, hợp máy chiếu.
- **Không bao giờ có tỷ lệ trơ:** đi kèm số review, và khoảng tin cậy 95% nếu bảng có. Biểu đồ AP luôn có vạch đoán bừa.
- **Số kiểu Việt:** `354.363`, `9,58%`, AP ba chữ số thập phân.
- **Che danh tính:**
  - Mã user không bao giờ hiện, kể cả trong tooltip và bảng số. Mỗi màn hình gọi là "User A", "User B" theo thứ tự xuất hiện, kèm số review:
    "User A, có 1 review".
  - Review hiện nguyên văn khi demo trực tiếp.
  - Nút **"Chế độ chụp ảnh"** trên menu đổi mọi review thành trích đoạn tối đa 12 từ. Bật nút này trước khi chụp cho slide và báo cáo. Ở chế độ này,
    phần gần trùng chỉ còn hai trích đoạn, độ giống và số từ.
- Mọi số ghi rõ là của Train, Validation, Test NYC hay ngoài NYC. Không báo F1 ở ngưỡng 0,5.
- Kết quả âm tính (P3, P4, P5 không giúp LightGBM ổn định) hiển thị cùng cỡ với kết quả dương tính.
- Mỗi biểu đồ có tooltip và nút xem bảng số.
- **Thiếu gói dữ liệu:** trang tra cứu hiện lệnh cần chạy, các trang khác vẫn dùng bình thường.

## 6. Kiểm tra và nghiệm thu

| Kiểm tra | Cách làm |
|---|---|
| Không lộ Test | Test chạy `make_ui_data` trên dữ liệu giả có ba tập, đòi hỏi không bảng nào chứa mã review Test, gồm cả `pairs` |
| Mọi trang mở được | `streamlit.testing.v1.AppTest` mở từng trang, có và không có `outputs/ui/` |
| Số khớp báo cáo | So vài số mốc trên trang với `results/`: AP của M2 trên ba tập (0,240 / 0,251 / 0,428); 59/64; 13,35% |
| Không lộ danh tính | Test mở các trang có user, đòi hỏi không có `user_id` hay `user_key` nào trên màn hình; bật chế độ chụp ảnh thì không đoạn review nào quá 12 từ |
| Không chạm Test | Test tìm trong `frontend/` và `make_ui_data.py`: không gọi `evaluate_test`, `evaluate_other_region`, `final_test=True`, không đọc `yelpzip_other` |
| Câu chữ | Test tìm các từ cấm trong `frontend/` |
| Tốc độ | Trang phân tích dưới 1 giây, tra cứu dưới 2 giây sau lần mở đầu |
| Nhìn thật | Mở ở 1366×768 và trên máy chiếu, không chữ nào bị cắt hay đè |

Xong toàn bộ khi: clone mới chạy được `streamlit run frontend/main.py` mà không cần `data/`; sau khi có gói dữ liệu thì các phần tra cứu và tương tác chạy đủ;
`python -m pytest -q` qua hết.

## 7. Lộ trình

**Một người làm toàn bộ giao diện**, lần lượt từ U1 tới U4. Các nhánh P1–P5 không viết code giao diện, chỉ soát trang về nhánh mình.

| Mốc | Việc | Phụ thuộc | Xong khi |
|---|---|---|---|
| **U1. Khung và kết quả chính** | `main.py`, `data.py`, `charts.py`, `text.py`, trang Tổng quan và Kết quả mô hình | Không | Hai trang chạy trên máy chưa có `data/`, đủ số của cả ba tập |
| **U2. Năm trang phân tích** | Lần lượt trang P1, P2, P3, P4, P5, phần chỉ cần `results/` | U1 | Số trên trang khớp báo cáo, mỗi nhánh đã soát trang của mình |
| **U3. Gói dữ liệu** | `make_ui_data.py` và test không lộ Test | Năm file đầu vào ở mục 3 | Bốn điều kiện dừng ở mục 3 đều có test |
| **U4. Tra cứu và tương tác** | Theo thứ tự: tra cứu review, tra cứu nhà hàng, ma trận nhóm, tự ghép điều kiện | U1, U3 | Đi hết kịch bản demo không lỗi |
| **U5. Tập dượt** | Chạy trên máy sẽ dùng để bảo vệ, bật chế độ chụp ảnh rồi chụp dự phòng từng trang, cả nhóm đi thử một lượt | U2, U4 | Chạy được khi ngắt mạng |

- **Mỗi nhánh soát gì:** câu kết luận, số liệu và phần giới hạn trên trang của mình, vì đó là người trả lời câu hỏi về trang khi bảo vệ.
  Soát một lượt sau U2, và một lượt sau U4 nếu trang có thêm phần tương tác.
- **U1 + U2 đã đủ để bảo vệ.** Nếu thiếu thời gian thì bỏ từ cuối U4 lên: tự ghép điều kiện, ma trận nhóm, tra cứu nhà hàng. Giữ tra cứu review tới cùng.
- **Xin năm file đầu vào ngay từ U1,** để U3 không phải chờ.
- Ảnh chụp ở U2 dùng luôn cho báo cáo và slide, là việc còn lại của cả nhóm trong [plan.md](plan.md).

**Kịch bản demo:** Tổng quan → P1 (người mới bị ẩn nhiều) → P2 (văn bản giúp thêm) → một review bắt đúng và một review **báo nhầm** ở trang tra cứu
→ P4 và nhà hàng `3962` (57 review trong đợt, 64,9% bị ẩn) đặt cạnh `4083` (đợt lớn hơn, 142 review, chỉ 5,6%) → P5 → Kết quả mô hình: Test NYC, rồi ngoài NYC.

## 8. Rủi ro

| Rủi ro | Cách xử lý | Còn lại |
|---|---|---|
| Số trên giao diện lệch báo cáo | Số trong biểu đồ **và trong câu kết luận** đều lấy từ `results/`, không gõ tay. Có test so số trên trang với file | Gần như hết |
| Vô tình chấm lại Test | Không chạy hai script chấm điểm nêu ở mục 3, test chặn trong code giao diện | Gần như hết |
| Dùng giao diện để dò luật hay tham số | Tự ghép điều kiện chỉ tính trên Train, không có thanh kéo ngưỡng của mô hình | Gần như hết |
| Người xem hiểu "bị ẩn" là "giả" | Câu chữ ở mục 5, nói rõ ngay câu mở đầu, demo luôn có một ca báo nhầm | Chỉ giảm được, vì không ai có nhãn thật giả |
| Người xem hiểu AP 0,428 ngoài NYC là "tốt hơn" | Vạch đoán bừa riêng cho từng tập và câu giải thích ngay dưới biểu đồ | Chỉ giảm được |
| Không xin được file đầu vào | Tự chạy lại bước 3 và 5. Chậm hơn nhưng không ảnh hưởng U1, U2 | |

## 9. Cần chốt

1. Ngày bảo vệ, để gắn ngày cho các mốc.
2. Ai gửi năm file đầu vào ở mục 3.
