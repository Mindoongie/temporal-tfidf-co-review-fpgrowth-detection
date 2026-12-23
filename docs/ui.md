# Giao diện: kế hoạch, đặc tả và lộ trình

Trạng thái: **đã xong code U1–U4**, dựng bằng HTML, CSS và JavaScript thuần, chờ P1–P5 soát nội dung. U5 (tập dượt) đã xong phần chạy thử trên máy phát triển, còn phần của cả nhóm ở mục 7. Bảy trang đầu chỉ cần `results/`; hai trang tra cứu và phần tương tác ở P3, P5 cần gói dữ liệu ở mục 3. Bám theo [plan.md](plan.md) và `results/` tại commit `98eb2ca`, khi cả 6 bước đã xong.

## 1. Giao diện để làm gì

Một trang web mở trên máy cá nhân, dùng khi bảo vệ đề tài và khi nhóm đọc lại kết quả. Người xem cần trả lời được ba câu:

1. Review bị bộ lọc Yelp ẩn khác review được hiển thị ở điểm nào, theo từng góc P1–P5?
2. Góc nào giúp đoán tốt hơn, góc nào không, và kết quả có giữ được trên Test NYC và ngoài NYC không?
3. Với một review hay một nhà hàng cụ thể, các con số đó trông ra sao?

**Không làm:**

- **Không có ô "dán review vào để kiểm tra thật giả".** Trang Thử viết review (mục 4.6) bắt người dùng chọn cả nhà hàng và hồ sơ người viết,
  vì mô hình cần lịch sử, và chỉ nói mô hình có nghi review **bị bộ lọc Yelp ẩn** hay không.
- Không đưa nguyên văn review lên mạng: `outputs/ui/` và `data/` không được phát tán. Muốn chia sẻ link thì chỉ dùng chế độ `--public` ở mục 4.6.
- Không có đăng nhập, không sửa dữ liệu, không train mô hình trong giao diện.

## 2. Các quyết định chính

| Vấn đề | Chọn | Lý do |
|---|---|---|
| Công cụ | **HTML, CSS, JavaScript thuần**. Không framework, không thư viện, không Node.js | Bấm đúp `index.html` là chạy, kể cả khi mất mạng. Bản đầu làm bằng Streamlit (commit `7d45598`) đã bỏ: khó bố cục theo ý, tương tác chậm |
| Nguồn số liệu | `frontend/build.py` xuất `results/*.csv` ra `web/data.js`, file này được commit | Trang mở bằng `file://` không đọc được CSV. Có test so `data.js` với `results/`, nên số không lệch báo cáo. Clone về là mở được, không cần `data/` |
| Trang tra cứu | Đọc một gói dữ liệu dựng sẵn trong `outputs/ui/` | Đọc bộ chính mất khoảng 12 giây và 350 MB RAM, nhãn thêm 9 giây, quá chậm để làm lúc mở trang |
| Test NYC và ngoài NYC | Chỉ hiện số tổng hợp từ `results/test_*` và `other_region_*`. Không có review nào của hai tập này trong gói dữ liệu | Hai tập đã chấm xong một lần. Xem từng ca sai trên Test dễ dẫn tới chỉnh mô hình theo Test |
| Quyền riêng tư | Luôn che mã user. Nguyên văn review chỉ hiện khi demo trực tiếp, ảnh chụp dùng trích đoạn | Slide, báo cáo và ảnh chụp dễ bị chuyển tiếp. Xem mục 5 |
| Mô hình ở trang tra cứu | **LightGBM M2 (P1+P2)**, nạp từ `outputs/models/lightgbm_m2.joblib` cùng ngưỡng đã chốt | Là mô hình chính của đề tài. Không train lại trong phần giao diện |

## 3. Luồng dữ liệu

```
results/*.csv ──► frontend/build.py ──► web/data.js ──► Tổng quan, P1–P5, Mô hình     (đều đã commit)

data/interim/yelpnyc/reviews + split ──┐
feat_behavior, feat_text, feat_anomaly ┤ scripts/make_ui_data.py
near_duplicate_pairs_yelpnyc.parquet ──┤   1. chỉ lấy Train và Validation
outputs/models/lightgbm_m2.joblib ─────┘   2. chấm Validation bằng mô hình đã lưu
                                           3. kiểm tra, rồi mới ghi
                                                   │
                                                   ▼
                                           outputs/ui/*.js ──► Tra cứu review, Tra cứu nhà hàng,
                                           (không commit)           Tự ghép điều kiện, Ma trận nhóm
```

```
frontend/
  data.py             nơi duy nhất đọc results/, đưa ba tập về một dạng cột
  build.py            xuất các bảng cần dùng ra web/data.js
  web/
    index.html        khung trang; nạp các file dưới theo thứ tự
    data.js           do build.py tạo, không sửa tay
    charts.js         định dạng số kiểu Việt, các biểu đồ dùng chung, tooltip, bảng số
    field.js          1.000 chấm tự xếp lại ở trang Tổng quan
    app.js            chuyển trang theo #địa-chỉ, phím ← →
    pages/            common, bundle (nạp gói dữ liệu, chế độ chụp ảnh, tên User A, B), overview, behavior, text, patterns,
                      anomaly, graph, models, try, review, restaurant; index.js xếp thứ tự menu
    style.css, fonts/ font tiếng Việt kèm giấy phép OFL
tests/test_web.py
scripts/make_ui_data.py, tests/test_ui_data.py      (U3)
```

- Dùng `<script src>` thường, không dùng `type="module"` hay `fetch`: trình duyệt chặn cả hai khi mở bằng `file://`. Ngoại lệ duy nhất là `pages/try.js`, gọi `/api/` của server trên máy này.
- Sửa số thì sửa ở `results/` rồi chạy `python frontend/build.py`. Câu chữ trong `pages/` lấy số từ `DATA`, không gõ tay.
- Hàm `pick` báo lỗi khi không khớp đúng một dòng, thay vì lặng lẽ hiện số sai.

### Gói dữ liệu `outputs/ui/`

Tạo bằng `python scripts/make_ui_data.py`, khoảng 250 MB. Mọi bảng chỉ có Train và Validation (302.056 review, 881 nhà hàng). Ghi thành file `.js`, chia theo nhà hàng, để trang chỉ nạp phần đang xem bằng thẻ `<script>`.

| File | Nội dung | Trang dùng |
|---|---|---|
| `manifest.js` | commit, ngày tạo, số dòng từng bảng, AP, precision, recall tính lại, danh sách nhà hàng, tên các yếu tố của mô hình | mọi trang |
| `index.js` | mỗi dòng một review Validation, xếp theo hạng: mã, nhà hàng, ngày, sao, số review của user, nhãn, hạng, trích đoạn 12 từ | tra cứu review |
| `r/<nhà hàng>.js` | mọi review của nhà hàng: ngày, tập, sao, nhãn, `user_key`, hạng; 8 yếu tố lớn nhất và phần còn lại (chỉ Validation); số review, số bị ẩn, sao trung bình, z 7 và 30 ngày, cờ đột biến theo tuần | cả hai trang tra cứu |
| `t/<nhà hàng>.js` | nguyên văn, cùng thứ tự với `r/` | cả hai trang tra cứu |
| `u/<0–127>.js` | lịch sử của user có từ 2 review, chỉ kèm trích đoạn | tra cứu review |
| `pairs.js` | 797 cặp gần trùng kèm nguyên văn hai phía. Đã bỏ cặp có một đầu thuộc Test | tra cứu review |
| `alerts.js` | 9 cảnh báo P5 và các cạnh user–nhà hàng | P5 |
| `items.js` | 11 thuộc tính của P3 và nhãn, **chỉ có Train**, mỗi review nén thành một số nguyên | P3 |

Đóng góp của 100 cột SVD cộng thành một yếu tố "nội dung". Hạng là số review có điểm từ mức đó trở lên, nên hai review bằng điểm có cùng hạng. Review cùng ngày xếp ngẫu nhiên,
vì thứ tự trong file nguồn luôn để review bị ẩn lên trước.

`user_key` là số ngẫu nhiên thay cho `user_id`, chỉ để nối bảng và lấy mẫu theo user. Phải xáo ngẫu nhiên, không đánh số theo thứ tự
`user_id`, vì thứ tự đó chứa thông tin về nhãn (`docs/data.md`). Gói dữ liệu không có `user_id`.

**Lấy từ code có sẵn:** `load_reviews`, `load_labels`, `load_features(branches=("behavior", "text", "anomaly"))`, `predict_baseline`,
`review_items`, `weekly_alerts`. Đóng góp từng cột lấy bằng `pred_contrib=True` của LightGBM, không cần thêm thư viện.

**Script dừng và không ghi gì khi:**

- còn bất kỳ `review_id` nào thuộc Test, hoặc còn cột `user_id`, trong một bảng;
- AP Validation khác dòng LightGBM M2 của `results/models_comparison.csv` (0,2404) quá 0,0005, hoặc precision và recall ở ngưỡng đã chốt khác
  `results/models_operating_point.csv` (0,2243 và 0,4748) quá mức đó;
- số cảnh báo P5 khác 9, hoặc danh sách khác `results/graph_recovery_restaurant_alerts.csv`;
- tổng đóng góp của một review không khớp điểm thô của mô hình;
- số review khớp của bất kỳ luật nào trong 443 luật khác `results/patterns_rules_filtered.csv`.

**File đầu vào.** Cần năm file không có trong repo: `feat_behavior`, `feat_text`, `feat_anomaly` (đặt vào `data/interim/yelpnyc/`),
`near_duplicate_pairs_yelpnyc.parquet` (vào `outputs/`) và `lightgbm_m2.joblib` (vào `outputs/models/`). Máy khác thì xin lại năm file này, hoặc chép thẳng thư mục `outputs/ui/`.
Tự tạo thì phải chạy bước 3 cho cả năm nhánh, rồi `compare_models.py` và `save_final_model.py`.

> **Không chạy `evaluate_test.py` và `evaluate_other_region.py` trên máy làm giao diện.** Hai script chỉ từ chối chấm lần hai khi thấy file điểm trong
> `outputs/`. Máy này không có file đó nên khóa không có tác dụng, chạy là chấm Test lần nữa. Giao diện chỉ cần bảng trong `results/`.

## 4. Đặc tả từng trang

Mỗi trang phân tích đi theo một khuôn: **tiêu đề là kết luận chính → vài phần, mỗi phần một nhận định bên trái và bằng chứng bên phải → cách đọc cho đúng.**
Nhận định lấy từ báo cáo trong `reports/`, không để giao diện tự sinh.

### 4.1 Tổng quan

- **Mở đầu bằng 1.000 chấm**, mỗi chấm khoảng 247 review Train, chấm đỏ là bị ẩn. Cuộn xuống thì chấm tự xếp lại qua bốn bước: lẫn vào nhau → theo số review
  của user → user mới tách theo số sao → user từ 10 review tách theo số sao. Người xem tự thấy câu trả lời: người viết là ai quan trọng hơn họ chấm mấy sao.
- **Kết quả chính trên Test NYC:** M2 đạt AP 0,251 (đoán bừa 0,100); trong 500 review bị nghi nhất, 46,5% đúng là bị ẩn, so với 10,0% khi chọn ngẫu nhiên.
  Hiện bằng hai lưới 100 chấm. Ngay bên cạnh ghi rõ: vẫn chưa đủ để thay bộ lọc.
- Dải thời gian Train / Validation / Test, và cỡ dữ liệu: 354.363 review, 914 nhà hàng.
- Năm dòng P1–P5, mỗi dòng một phát hiện, hai thanh so sánh, một ô "có giúp mô hình không" và liên kết tới trang:

| Nhánh | Phát hiện (Train/Validation) | Giúp mô hình không |
|---|---|---|
| P1 | Độ mới của tài khoản là tín hiệu mạnh nhất | Baseline |
| P2 | Review dài mà trùng của user khác bị ẩn 71,7%, nhưng rất hiếm. Review bị ẩn ngắn hơn (86 so với 129 từ) | **Có**, cả hai mô hình, cả ba tập |
| P3 | "1 sao + user 1 review + nhà hàng tới 50 review" bị ẩn 47,5% trên Train, 30,3% trên Validation | Không |
| P4 | Đợt đột biến bị ẩn nhiều hơn một chút (13,35% so với 9,44%). Phương pháp không nhãn đoán kém: AP cao nhất 0,119 | Chỉ giúp LR một chút |
| P5 | Tìm lại 59/64 nhóm giả lập. Vẫn báo nhầm 14/16 đợt khách hợp lệ cùng chấm 5 sao | Không |

### 4.2 Năm trang phân tích P1–P5

| Trang | Hình chính | Phần phụ | File `results/` |
|---|---|---|---|
| **P1 Hành vi** | Bảng nhiệt số review của user × số sao, đổi được giữa tỷ lệ bị ẩn và phần đóng góp vào tổng số bị ẩn | User gần như bị ẩn hết hoặc hiện hết; độ quan trọng đặc trưng; AUC theo nhóm user; AUC theo quý | `behavior_filter_rate`, `_label_by_user`, `_importance`, `_segments`, `_drift` |
| **P2 Văn bản** | AP của hành vi, văn bản và cả hai; đổi giữa mọi user và user chỉ có 1 review | Tỷ lệ bị ẩn khi gần trùng, theo độ dài và độ giống; từ ngữ hai phía; bốn kiểu đúng/sai | `text_models`, `_segments`, `_duplicate_by_length`, `_duplicate_rate`, `_terms`, `_style`, `_errors` |
| **P3 Luật và nhóm** | **Ghép điều kiện** trên 443 luật: bấm chọn đặc điểm, xem tỷ lệ bị ẩn và điều kiện nào nên thêm | 10 luật mạnh nhất, Train so với Validation; tỷ lệ theo năm; trong nhóm so với user **cùng mức hoạt động** | `patterns_rules_filtered`, `_rules_by_year`, `_group_rate_by_activity`, `_group_labels` |
| **P4 Đột biến** | Tỷ lệ bị ẩn trong và ngoài đợt, theo số review của user | Tỷ lệ theo ngưỡng z, kèm đường **bỏ nhà hàng góp nhiều nhất**; 20 đợt lớn, bấm vào chấm để xem; phương pháp không nhãn | `anomaly_burst_by_user`, `_burst_thresholds`, `_burst_episodes`, `_models` |
| **P5 Quan hệ** | Mặt phẳng tìm lại được × báo nhầm. Đổi sang "Cùng chấm 5 sao" thì chấm P5 trượt khỏi vùng tốt | Số nhóm phải xem theo cách chấm điểm; 9 cảnh báo trên dữ liệu gốc | `graph_recovery_by_seed`, `graph_ranking_summary`, `graph_recovery_restaurant_alerts` |

Hai phần tương tác cần gói dữ liệu, thiếu gói thì phần còn lại của trang vẫn dùng được:

- **P3, ghép điều kiện ngoài 443 luật.** Không có gói thì chỉ ghép được các tổ hợp đã thành luật. Có gói dữ liệu thì chọn giá trị cho tối đa 5 trong 11 thuộc tính, xem số review khớp và tỷ lệ bị ẩn **trên Train**, khoảng tin cậy
  lấy mẫu theo user. Số Validation chỉ hiện khi tổ hợp trùng một trong 443 luật đã có trong `patterns_rules_filtered.csv`.
  Dưới 100 review thì ghi "quá ít để kết luận" thay cho tỷ lệ. Luôn kèm dòng: "Để khám phá, không dùng để chọn luật hay tham số".
- **P5, ma trận nhóm.** Chọn một cảnh báo, hiện bảng user × nhà hàng, ô có review thì ghi số sao. Nhóm chỉ có 4–18 user và 3–4 nhà hàng nên
  ma trận dễ đọc hơn sơ đồ mạng. Ghi rõ: "Chỉ là trường hợp nên xem, không có bằng chứng bơm review".

### 4.3 Mô hình

Trang quan trọng nhất khi bảo vệ. Mặc định hiện LightGBM, đổi sang LR được. Bốn phần, theo thứ tự (cuối trang có bảng dao động theo 4 seed):

| Phần | Biểu đồ | File `results/` |
|---|---|---|
| **1. Kết quả có giữ được không** | Ba ô cạnh nhau: Validation NYC, **Test NYC**, ngoài NYC. Mỗi ô là AP của M1–M5 kèm khoảng tin cậy và vạch đoán bừa riêng (0,096 / 0,100 / 0,173). M2 được làm nổi | `models_comparison`, `test_comparison`, `other_region_comparison` |
| **2. Nhánh nào đóng góp** | Chênh AP kèm khoảng tin cậy và vạch 0. Chọn phép thử: thêm dần M1→M5 (có cả ba tập), bỏ từng nhánh, P1 + từng nhánh, P1+P2 + từng nhánh (chỉ có Validation) | như trên |
| **3. Dùng để lọc thì sao** | 100 chấm: bắt đúng, báo oan, bỏ sót, cho qua đúng ở ngưỡng đã chốt. Precision trong 500, 1.000, 5.000 review bị nghi nhất, cạnh tỷ lệ bị ẩn chung. | `models_operating_point`, `test_operating_point`, `other_region_operating_point` |
| **4. Mạnh yếu ở đâu** | AP và AUC theo số review của user, Validation cạnh Test. Bảng dao động theo 4 seed | `models_segments`, `test_segments`, `other_region_segments`, `models_seeds` |

Câu phải có trên trang:

- "AP ngoài NYC cao hơn chủ yếu vì vùng này có nhiều review bị ẩn hơn, không có nghĩa mô hình giỏi hơn." Không nối ba ô bằng đường hay xếp hạng chúng.
- "M4 có AP cao nhất trên Test (0,257), nhưng mô hình chính vẫn là M2 vì đã chốt trước khi mở Test."
- "Ở user từ 10 review, AP của M2 giảm từ 0,513 (Validation) xuống 0,148 (Test)." Đây là kết quả xấu nên phải thấy ngay, không nằm trong phần thu gọn.
- "77,1% review bị M2 nghi trên Test thực ra được Yelp hiển thị."

Không có thanh kéo ngưỡng của mô hình: ngưỡng đã chốt từ Validation, kéo thử trên Test là dò lại.

`data.py` và `build.py` đưa các bảng về cùng một dạng trước khi xuất:

- Ba bộ bảng `models_`, `test_`, `other_region_` ghi cột khác nhau: precision là `precision_at_best_threshold` hay `precision_binary`; ngoài NYC có thêm
  cột `subset`, mặc định lấy "toàn bộ vùng".
- **Cột `dap` có mốc khác nhau.** Ở bảng P1–P4 (`*_models.csv`) là chênh so với P1. Ở M1–M5 là chênh so với bậc trước, và chỉ `models_comparison.csv`
  ghi mốc đó trong cột `compared_to`. Biểu đồ phải ghi rõ mốc.
- Tên mô hình ở trang P1–P4 khác nhau: "LightGBM đủ P1" ở P1 và P4, còn P2 và P3 ghi "P1" kèm cột `algorithm`. P4 dùng cột `kind`.
- Dòng "luật mạnh nhất" trong `patterns_models.csv` ghi `algorithm = LightGBM` dù không phải mô hình, phải tách riêng.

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
- Kéo chọn khoảng thời gian (hoặc nhập hai ô ngày) thì danh sách review bên dưới lọc theo. Khoảng kéo luôn tròn tuần. Địa chỉ `#tra-cuu-nha-hang/3962/2014-05-19/2014-06-22` mở thẳng một đợt.
- Bộ dữ liệu chỉ có mã, không có tên nhà hàng. Không gọi nhà hàng nào là "gian lận".

### 4.6 Thử viết review

Người xem tự nhập một review và xem mô hình có nghi nó bị bộ lọc Yelp ẩn hay không. Đây là trang duy nhất cần server, vì phải chạy mô hình:

```bash
python scripts/make_demo.py      # một lần, ghi outputs/demo/
python scripts/run_demo.py       # mở http://127.0.0.1:8000, dừng bằng Ctrl+C
```

- **Nhập:** nhà hàng có thật trong dữ liệu, số sao, bài viết tiếng Anh, và người viết (tài khoản mới, thỉnh thoảng viết, viết lâu năm, hoặc tự chỉnh).
  Hai hồ sơ sau lấy theo trung vị của user Validation có 3–9 review và từ 10 review.
- **Hiện:** gắn cờ hay không ở ngưỡng đã chốt; bị nghi hơn bao nhiêu phần trăm review Validation; tỷ lệ bị ẩn thật của 1.000 review Validation có điểm gần nhất;
  cùng bài viết đó với ba hồ sơ mẫu; lý do chia theo năm nhánh.
- **Lý do theo năm nhánh:** P1 và P2 hiện đóng góp vào điểm, chung một thang, vì mô hình M2 chỉ gồm hai nhánh này. P3 (luật mà review khớp), P4 (nhịp review của nhà hàng) và
  P5 (người viết trong 30 ngày, cảnh báo nhóm) nằm riêng dưới tiêu đề "Không tính vào điểm, chỉ để đối chiếu". Không gán điểm cho ba nhánh này.
- **Không hiện điểm như xác suất**, vì mô hình dùng `class_weight=balanced`.
- **Cách tính:** ghép review của nhà hàng, lịch sử giả định và review mới thành một bảng nhỏ rồi gọi chính hàm đặc trưng của P1 và P2. Ngày viết là ngày cuối của
  Validation (20/07/2014). Không dùng review Test.
- **Gần trùng** tính Jaccard chính xác, không qua LSH, nên có thể tìm thêm vài cặp mà bước 3 bỏ sót.
- `make_demo.py` fit lại TF-IDF và SVD trên Train rồi đối chiếu với `feat_text`, kiểm tra AP Validation, và chấm lại 300 review Validation có thật. Lệch thì dừng.
- **Server** (`src/demo/server.py`) dùng thư viện chuẩn của Python, chỉ nghe ở `127.0.0.1`, chỉ đưa ra `frontend/web/` và `outputs/ui/`, không lưu review đã nhập.
  Mở `index.html` bằng cách bấm đúp thì trang này hiện lệnh cần chạy, các trang khác vẫn dùng bình thường.

**Mở link tạm thời cho người khác thử.** Hai cửa sổ lệnh, máy phải bật và không Sleep:

```bash
python scripts/run_demo.py --public                      # chặn outputs/ui/, nhận link trycloudflare.com
cloudflared tunnel --url http://127.0.0.1:8000           # in ra link công khai; cài: winget install --id Cloudflare.cloudflared
```

Ở chế độ này hai trang tra cứu và phần tương tác ở P3, P5 báo chưa có dữ liệu. Tối đa 4 lượt chấm cùng lúc. Không có `--public` thì server từ chối
mọi truy cập qua link. Chạy lại `cloudflared` thì link đổi. Nhấn Ctrl+C ở cả hai cửa sổ là đóng.

## 5. Quy tắc hiển thị

- **Bố cục:** nhận định bên trái, bằng chứng bên phải; bên trái dính lại khi cuộn. Màn hẹp thì xếp thành một cột.
- **Mạch trang:** Tổng quan → P1 → P2 → P3 → P4 → P5 → Mô hình → Thử viết review → Tra cứu review → Tra cứu nhà hàng. Menu xếp theo thứ tự này, cuối trang có hai nút "Trang trước" và "Trang sau" hình mũi tên, phím ← → cũng chuyển trang,
  nên khi bảo vệ chỉ cần đi thẳng.
- **Nút, khung, menu dùng màu trung tính** để màu chỉ còn nghĩa của dữ liệu. Nút đang chọn phải nhìn ra ngay. Riêng hai nút chuyển trang ở cuối trang tô xanh biển cho dễ thấy.
- **Chuyển động chỉ dùng khi có nghĩa:** chấm xếp lại, thanh và chấm trượt tới giá trị mới khi đổi lựa chọn. Tắt hết khi máy đặt giảm chuyển động.
- **Font:** VL Fourth Medium cho tiêu đề trang và tiêu đề từng phần; Inter cho nội dung, số liệu, biểu đồ và nút bấm. Để sẵn trong `web/fonts/`.
- **Nguồn tham khảo thiết kế:** taste-skill, ui-ux-pro-max, shadcn/ui, Magic UI, React Bits, scroll-world. Chỉ lấy nguyên tắc và ý tưởng, không chép mã.
- **Câu chữ:** "bị bộ lọc Yelp ẩn" và "được hiển thị". Cấm "review giả", "spam", "gian lận", "YelpChi".
- **Màu có nghĩa cố định:** đỏ san hô `#ea4649` là bị ẩn, xanh biển `#006fa8` là kết quả mô hình, xám là mốc so sánh, xanh xám nhạt là được hiển thị.
  Hai màu chính đã kiểm độ tương phản và độ phân biệt với người mù màu. Màu nền và chữ ngả cùng tông xanh.
  Không gán màu riêng cho P1–P5. Màu luôn có chữ đi kèm. Menu, đầu trang và phần kết quả chính nằm trên nền xanh đậm `#0b3040`;
  thân trang nền xanh rất nhạt `#e9f1f3`, biểu đồ nằm trong khung trắng.
- **Không để tỷ lệ trơ:** số review và khoảng tin cậy 95% (nếu bảng có) nằm trên hình, trong tooltip hoặc bảng số. Biểu đồ AP luôn có vạch đoán bừa.
- **Số kiểu Việt:** `354.363`, `9,58%`, AP ba chữ số thập phân.
- **Che danh tính:**
  - Mã user không bao giờ hiện, kể cả trong tooltip và bảng số. Mỗi màn hình gọi là "User A", "User B" theo thứ tự xuất hiện, kèm số review:
    "User A, có 1 review".
  - Review hiện nguyên văn khi demo trực tiếp.
  - Nút **"Chế độ chụp ảnh"** trên menu, hoặc `index.html?chup-anh`, đổi mọi review thành trích đoạn tối đa 12 từ. Bật nút này trước khi chụp cho slide và báo cáo. Ở chế độ này,
    phần gần trùng chỉ còn hai trích đoạn, độ giống và số từ.
- Mọi số ghi rõ là của Train, Validation, Test NYC hay ngoài NYC. Không báo F1 ở ngưỡng 0,5.
- Kết quả âm tính (P3, P4, P5 không giúp LightGBM ổn định) hiển thị cùng cỡ với kết quả dương tính.
- Biểu đồ có tooltip, dùng được bằng bàn phím; phần nhiều số có mục "Xem số liệu".
- **Thiếu gói dữ liệu:** trang tra cứu (U4) hiện lệnh cần chạy, các trang khác vẫn dùng bình thường.

## 6. Kiểm tra và nghiệm thu

| Kiểm tra | Cách làm |
|---|---|
| Không lộ Test | Test chạy `make_ui_data` trên dữ liệu giả có ba tập, đòi hỏi không bảng nào chứa mã review Test, gồm cả `pairs` |
| Mọi trang mở được | `tests/test_web.py` mở từng trang bằng Chrome hoặc Edge chạy ẩn; máy không có trình duyệt thì bỏ qua |
| Số khớp báo cáo | Test đòi `data.js` đúng bằng thứ `build.py` xuất từ `results/`, và các số mốc phải hiện trên trang: 0,240; 0,251; 59/64; 13,35% |
| Chạy không cần mạng | Test tìm liên kết ra ngoài, `fetch`, module, và file bị thiếu |
| Không lộ danh tính | Test dựng gói từ dữ liệu giả rồi mở các trang có user, đòi hỏi không có `user_id` hay `user_key` nào trên màn hình; bật chế độ chụp ảnh thì không đoạn review nào quá 12 từ |
| Không chạm Test | Test tìm trong `frontend/` và `make_ui_data.py`: không gọi `evaluate_test`, `evaluate_other_region`, `final_test=True`, không đọc `yelpzip_other` |
| Câu chữ | Test tìm các từ cấm trong `frontend/` |
| Tốc độ | Trang phân tích dưới 1 giây, tra cứu dưới 2 giây |
| Thử viết review | `tests/test_demo.py`: điểm trùng với cách tính cả bảng, đầu vào sai bị từ chối, server không đưa ra `data/` |
| Nhìn thật | Mở ở 1366×768, 1920 và trên máy chiếu, không chữ nào bị cắt hay đè |

Xong toàn bộ khi: clone mới bấm đúp `frontend/web/index.html` là chạy, không cần `data/`; sau khi có gói dữ liệu thì các phần tra cứu và tương tác chạy đủ;
`python -m pytest -q` qua hết.

## 7. Lộ trình

**Một người làm toàn bộ giao diện**, lần lượt từ U1 tới U4. Các nhánh P1–P5 không viết code giao diện, chỉ soát trang về nhánh mình.

| Mốc | Việc | Phụ thuộc | Xong khi |
|---|---|---|---|
| **U1. Khung và kết quả chính** | `data.py`, `build.py`, `charts.js`, `app.js`, trang Tổng quan và Mô hình | Không | Hai trang chạy trên máy chưa có `data/`, đủ số của cả ba tập |
| **U2. Năm trang phân tích** | Lần lượt trang P1, P2, P3, P4, P5, phần chỉ cần `results/` | U1 | Số trên trang khớp báo cáo, mỗi nhánh đã soát trang của mình |
| **U3. Gói dữ liệu** (xong) | `make_ui_data.py` và test không lộ Test | Năm file đầu vào ở mục 3 | Bốn điều kiện dừng ở mục 3 đều có test |
| **U4. Tra cứu và tương tác** (xong) | Theo thứ tự: tra cứu review, tra cứu nhà hàng, ma trận nhóm, tự ghép điều kiện | U1, U3 | Đi hết kịch bản demo không lỗi |
| **U5. Tập dượt** | Chạy trên máy sẽ dùng để bảo vệ, bật chế độ chụp ảnh rồi chụp dự phòng từng trang, cả nhóm đi thử một lượt | U2, U4 | Chạy được khi ngắt mạng |

- **Mỗi nhánh soát gì:** câu kết luận, số liệu và phần giới hạn trên trang của mình, vì đó là người trả lời câu hỏi về trang khi bảo vệ.
  Soát một lượt sau U2, và một lượt sau U4 nếu trang có thêm phần tương tác.
- **U1 + U2 đã đủ để bảo vệ.** Nếu thiếu thời gian thì bỏ từ cuối U4 lên: tự ghép điều kiện, ma trận nhóm, tra cứu nhà hàng. Giữ tra cứu review tới cùng.
- Ảnh chụp ở U2 dùng luôn cho báo cáo và slide, là việc còn lại của cả nhóm trong [plan.md](plan.md).

**Kịch bản demo:** Tổng quan → P1 (người mới bị ẩn nhiều) → P2 (văn bản giúp thêm) → một review bắt đúng và một review **báo nhầm** ở trang tra cứu
→ mời người xem tự viết một review, rồi đổi hồ sơ người viết → P4 và nhà hàng `3962` (57 review trong đợt, 64,9% bị ẩn) đặt cạnh `4083` (đợt lớn hơn, 142 review, chỉ 5,6%) → P5 → Mô hình: Test NYC, rồi ngoài NYC.

Hai review nên dùng, mở thẳng bằng cách thêm vào sau `index.html`:

| | Địa chỉ | Vì sao chọn |
|---|---|---|
| Bắt đúng | `#tra-cuu-review/yelpzip_0504605` | Hạng 24, user chỉ có 1 review, trùng 100% với review của user khác. Yelp cũng ẩn |
| Báo nhầm | `#tra-cuu-review/yelpzip_0029406` | Hạng 9, cũng trùng 100% với review của user khác, nhưng Yelp vẫn hiển thị |

**U5 đã làm (21/12/2026, máy phát triển, Chrome):** chép riêng `frontend/web/` và `outputs/ui/` sang thư mục khác, ngắt mạng rồi đi hết kịch bản, không lỗi.
Chụp dự phòng 50 ảnh 1920×1080 ở chế độ chụp ảnh, để ở `outputs/ui_screens/` (không commit).

**U5 còn lại, cả nhóm làm:**

- Chép `frontend/web/` và `outputs/ui/` sang máy sẽ bảo vệ, giữ nguyên hai đường dẫn này, tắt Wi-Fi rồi đi hết kịch bản, có nối máy chiếu.
- Chép `outputs/ui_screens/` sang máy đó và một USB.
- P1–P5 soát trang của mình, rồi cả nhóm đi thử một lượt.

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
