# Định hướng lại dự án phát hiện review giả trên Yelp

**Trạng thái: đã chốt (20/12/2026). Đã xong bước 1 và 2; bước 3 chưa bắt đầu.** Bản này là kế hoạch chung của nhóm: dữ liệu dùng gì, pipeline chạy thế nào, 5 người làm gì, và khác hướng cũ ở đâu.

## 1. Bối cảnh dữ liệu

### 1.1 Các bộ Yelp

Cả ba bộ do cùng một nhóm nghiên cứu crawl từ Yelp, cùng một kiểu nhãn, chỉ khác phạm vi:

| Bộ | Phạm vi | Review | User | Nhà hàng | Tỷ lệ bị lọc |
| --- | --- | --- | --- | --- | --- |
| YelpChi | Khách sạn và nhà hàng ở Chicago | 67.395 | 38.063 | 201 | \~13% |
| YelpNYC | Nhà hàng ở New York | 359.052 | 160.225 | 923 | 10,27% |
| YelpZip | Nhà hàng ở NY, NJ, PA, CT, VT (chứa gần trọn YelpNYC) | 608.598 | 260.277 | 5.044 | \~13% |

YelpChi **không** nằm trong YelpZip (khác thành phố, khác đợt crawl) và nhóm không xin được. Yelp Open Dataset (yelp.com/dataset) không có nhãn; YelpChi.mat (DGL/PyG) không có văn bản, user, ngày. Cả hai đều không dùng được.

### 1.2 Nguồn dữ liệu của nhóm

File `Yelp-Dataset.zip` chứa `yelpzip.csv` (608.458 review) và metadata YelpNYC. Đây là bản tải lại của YelpZip thật: phần NYC tách ra có tỷ lệ bị lọc khớp đúng 10,27% như bản chính thức. **Nhóm dùng file này.** Mã băm SHA-256 và trích dẫn Rayana & Akoglu (2015) đã ghi ở `docs/data.md`; **còn thiếu nơi tải và ngày tải, P1 bổ sung**. Trong báo cáo gọi là “YelpNYC / YelpZip (bản phân phối lại)”, không gọi là YelpChi.

### 1.3 Nhãn có nghĩa là gì

Nhãn là quyết định của **bộ lọc tự động của Yelp**: review bị chuyển vào mục “not recommended” (bị ẩn, không tính vào số sao) = 1, review được hiển thị = 0. Không có người xác nhận review nào thật sự giả. Bộ lọc dựa nhiều vào hành vi tài khoản. Ví dụ trên YelpNYC (tính trên Train và Validation): review của user chỉ có 1 review bị lọc 23%, của user có từ 10 review trở lên chỉ bị lọc 1,6%; review 1 sao bị lọc 27%, review 3–4 sao khoảng 7–8%.

Hệ quả: trong báo cáo viết “review bị bộ lọc Yelp ẩn”, không viết “review giả”; và mọi đặc trưng khác phải chứng minh được mình vượt qua baseline hành vi.

Đặc điểm dữ liệu cần nhớ khi thiết kế đặc trưng: chỉ có 6 thông tin gốc (user, nhà hàng, số sao, **ngày** không có giờ, văn bản, nhãn); ở NYC **82% user chỉ viết 1–2 review** và viết 44% số review; mỗi nhà hàng trung bình \~390 review.

## 2. Dự án cũ: đã làm gì và vì sao phải đổi

- **Dữ liệu cũ:** bộ chính 67k review, 200 nhà hàng, do nhóm tự cắt từ YelpZip cho bằng cỡ YelpChi; cách cắt ưu tiên nhà hàng có nhiều người review trùng nhau (thiên lệch theo đúng tín hiệu cần tìm). YelpNYC chỉ dùng đo tốc độ.
- **Pipeline cũ:** cắt 67k → chia thời gian 70/15/15 → B0/B1 (đặc trưng review, TF-IDF, hành vi) → B2 (đồng đánh giá theo cặp) → B3 (nhóm FP-Growth + độ giống văn bản trong nhóm + chỉ số thời gian của nhóm) → LR/LightGBM → so B0 < B1 < B2 < B3; thêm 8 nhóm cấu kết giả lập.
- **Kết quả cũ:** B1 AP 0,342; B3 AP 0,336, tức phần nhóm không giúp gì. Nhóm chỉ phủ \~1% review. Trên dữ liệu giả lập, mô hình gần như mù và gắn cờ nhầm cả 2 nhóm đối chứng hợp lệ.
- **Vì sao hỏng:** cả 5 người cùng đổ vào một con số B3; TV3 và TV4 tính trên nhóm của TV2 nên chỉ áp dụng được cho 1% review; không ai có kết quả riêng.

## 3. Câu hỏi chung của đề tài

**“Những review bị bộ lọc Yelp ẩn đi khác review bình thường ở điểm nào, nhìn từ năm góc khai phá: hành vi, văn bản, luật kết hợp và tập phổ biến, bất thường theo thời gian, và quan hệ user–nhà hàng? Ghép các góc đó lại có đoán tốt hơn không?”**

Kết quả âm tính (một góc không giúp được) vẫn là phát hiện hợp lệ và được báo cáo thẳng.

## 4. Dữ liệu đã chốt

| Vai trò | Dữ liệu | Dùng để làm gì |
| --- | --- | --- |
| **Bộ chính** | YelpNYC, 914 nhà hàng, \~354k review (đã có ở `data/interim/yelpnyc/`) | Mọi việc khai phá, train, chọn tham số và Test chính |
| Chia bộ chính theo thời gian (đã khóa) | Train 69,8%, tới 29/12/2013 / Validation 15,5%, tới 20/07/2014 / **Test NYC 14,8%, tới 07/01/2015** | Test NYC là **kết quả chính**, chạy một lần ở cuối |
| **Bộ kiểm tra thêm** (làm nếu kịp) | Phần YelpZip ngoài bộ YelpNYC, 4.130 nhà hàng, \~254k review (đã có ở `data/interim/yelpzip_other/`, chưa mở trước bước 6) | Chạy pipeline đã chốt một lần, không chỉnh gì, để xem kết quả có giữ được ở vùng khác không |
| **Bộ phát triển** | 80 nhà hàng chọn ngẫu nhiên từ YelpNYC, chỉ Train và Validation, \~35k review (đã có ở `data/interim/yelpnyc_dev/`) | Viết code và thử nhanh; không rút kết luận vì lịch sử user bị thiếu |
| Bỏ | Bộ 67k cũ | Chỉ để ở phụ lục nếu cần, ghi rõ là chọn mẫu thiên lệch |

Với bộ kiểm tra thêm: tính đặc trưng chỉ trên dữ liệu vùng đó; ghi % user trùng với NYC (12,3%); 9 nhà hàng NYC không ghép được không có trong YelpZip nên không phải loại thêm; so AP theo tỷ lệ bị lọc của từng vùng (NYC \~10%, vùng khác ước khoảng 16–18%, suy từ tỷ lệ \~13% của cả YelpZip, số thật tính ở bước 6). **Luôn báo cáo cả Test NYC và vùng khác**, không chọn bộ để báo sau khi thấy kết quả.

## 5. Pipeline mới

```
Yelp-Dataset.zip
   │  Bước 1: Tách & chuẩn hóa
   ▼
yelpnyc/reviews.parquet  (+ yelpzip_other/reviews.parquet, để dành)
   │  Bước 2: Chia theo thời gian & mốc tuần
   ▼
yelpnyc/split.parquet   [Train 70% | Val 15% | Test 15% mới nhất]
   │  Bước 3: 5 nhánh tạo đặc trưng, song song, KHÔNG dùng nhãn
   ├─ P1 Hành vi            → feat_behavior.parquet
   ├─ P2 Văn bản            → feat_text.parquet
   ├─ P3 Luật kết hợp/FP    → feat_patterns.parquet + bảng nhóm
   ├─ P4 Bất thường/thời gian → feat_anomaly.parquet
   └─ P5 Quan hệ/đồ thị     → feat_graph.parquet + đánh giá giả lập
   │  Bước 4: Mỗi nhánh phân tích riêng (kết quả của từng người)
   │  Bước 5: Ghép theo review_id → LR + LightGBM → so sánh trên Validation
   ▼
   Bước 6: Test NYC 1 lần (+ vùng khác 1 lần) → báo cáo
```

**Bước 1 – Tách và chuẩn hóa** (P1, **đã xong**): tách 914 nhà hàng NYC và phần còn lại; chuẩn hóa về các cột `review_id, user_id, product_id, timestamp, rating, text, label` (kèm `label_raw`, `dataset` để truy vết; `timestamp` là ngày, không có giờ). Chạy bằng `scripts/make_yelpnyc.py`.

**Bước 2 – Chia tập và mốc tuần** (P1, **đã xong và đã khóa**): chia theo thời gian 70/15/15, cắt ở ranh giới tuần; gắn mỗi review vào một tuần (`snapshot_id`, Chủ nhật cuối tuần); xuất `split.parquet` dùng chung. Chạy bằng `scripts/make_split.py`. Sau bước này không ai tự chia lại.

**Bước 3 – Tạo đặc trưng** (5 nhánh song song): mỗi nhánh đọc dữ liệu bằng `load_reviews()` trong `src/data/dataset.py` (review kèm tập và tuần, không có nhãn; xem `docs/data.md`), xuất một file `feat_<nhánh>.parquet` gồm `review_id` + các cột đặc trưng, đủ mọi review, lưu bằng `save_features()` (quy ước ở `docs/schema.md`). Không nhánh nào dùng nhãn, không nhánh nào chờ nhánh nào. P1, P2 là đặc trưng cơ bản (tính trực tiếp); P3, P4, P5 là đặc trưng do thuật toán khai phá không giám sát tạo ra.

**Bước 4 – Phân tích riêng:** mỗi người trả lời câu hỏi của mình, có thể dùng nhãn để đối chiếu trên Train/Validation. Đây là kết quả riêng, đưa thẳng vào báo cáo, đồng thời cho biết sơ bộ đặc trưng nào hứa hẹn. Luật kết hợp dẫn tới “bị lọc” của P3 thuộc bước này vì cần nhãn: tìm luật trên Train, kiểm lại trên Validation, không đưa vào mô hình. **Không loại nhánh nào ở bước này.**

**Bước 5 – Ghép và kiểm chứng:** nối mọi file đặc trưng theo `review_id`, train và so sánh trên Validation (chi tiết ở mục 7). Đây là nơi quyết định nhánh nào thực sự giúp mô hình.

**Bước 6 – Test và báo cáo:** chốt cấu hình, chạy một lần trên Test NYC, nếu kịp thì một lần trên vùng khác, báo cả hai.

| Bước | Dùng nhãn? | Mục đích |
| --- | --- | --- |
| 3 | Không | Tạo đặc trưng |
| 4 | Có, chỉ để đối chiếu, trên Train/Validation | Kết quả và phân tích riêng của từng người |
| 5 | Có, để train và chấm trên Validation | Kiểm chứng nhánh nào thực sự giúp |
| 6 | Có, để chấm, một lần | Kết quả cuối |

## 6. Năm nhánh và phân công

| Nhánh | Kỹ thuật khai phá | Câu hỏi riêng | Đặc trưng xuất ra (ví dụ) | Kết quả riêng ở bước 4 | Code cũ dùng lại |
| --- | --- | --- | --- | --- | --- |
| **P1 Hành vi** (kiêm tầng dữ liệu chung) | Tiền xử lý, EDA, phân lớp | Chỉ với hành vi và số sao, đoán được bộ lọc Yelp tới đâu? Đặc trưng nào quan trọng nhất? | có phải review đầu tiên của user; số review của user tới lúc đó; số ngày từ review đầu; số sao cực đoan; độ lệch so với điểm TB nhà hàng; số review user viết trong cùng ngày | AP/AUC baseline hành vi, độ quan trọng đặc trưng, tách user mới/cũ | `src/data/` (schema, snapshot, chia tập, kiểm rò rỉ), `src/behavior/` (cần tách TF-IDF và thống kê văn bản sang P2), `src/eval/metrics.py`, `src/eval/baseline.py` |
| **P2 Văn bản** | TF-IDF/n-gram, đặc trưng phong cách, MinHash/LSH | Văn bản có thêm thông tin ngoài hành vi không? Review gần trùng có hay bị lọc hơn không? | TF-IDF (fit trên Train); độ dài; tỷ lệ chữ hoa; dấu chấm than; từ ngôi thứ nhất; độ giống nhất với review trước đó | AP chỉ văn bản và văn bản + hành vi; tỷ lệ bị lọc trong cụm gần trùng; phân tích lỗi | `src/text/` |
| **P3 Luật kết hợp và tập phổ biến** | Luật kết hợp (Apriori/FP-Growth) trên thuộc tính rời rạc hóa; tập phổ biến để tìm nhóm user | Tổ hợp thuộc tính nào dẫn tới “bị lọc” với độ tin cậy cao? Nhóm user hay review cùng nhau có bị lọc nhiều hơn không? | số tổ hợp thuộc tính phổ biến mà review khớp (tìm trên Train, không dùng nhãn); support cao nhất trong các tổ hợp đó; có thuộc nhóm không; cỡ nhóm | Top luật dẫn tới “bị lọc” theo support/confidence/lift (tìm trên Train, kiểm lại trên Validation); mô tả nhóm; tỷ lệ bị lọc trong/ngoài nhóm; độ phủ | `src/patterns/` (giao dịch; tìm nhóm bằng tập phổ biến đóng LCM thay FP-Growth vì FP-Growth quá chậm). Luật kết hợp chưa có code |
| **P4 Bất thường và thời gian** | Phát hiện đột biến theo nhà hàng; Isolation Forest, LOF | Các đợt tăng review đột ngột có chứa nhiều review bị lọc không? Phương pháp không nhãn bắt được bao nhiêu? | review có nằm trong đợt đột biến; mức đột biến của nhà hàng 7/30 ngày; điểm bất thường | Biểu đồ đột biến; AP của phương pháp không nhãn so với P1 | `src/anomaly/novelty.py` (phải truyền cột của P4, mặc định đang lấy cột của P3 và P5); viết lại phần thời gian từ `src/anomaly/temporal.mjs` sang Python |
| **P5 Quan hệ user–nhà hàng** | Đồ thị hai phía nhìn từ phía nhà hàng; bơm nhóm cấu kết giả lập | Nhà hàng nào đang bị bơm review? So với cách tìm nhóm của P3, cách nào tìm lại nhóm giả lập tốt hơn và ít báo nhầm đợt tăng hợp lệ hơn? | tỷ lệ reviewer mới của nhà hàng 30 ngày gần đây; mức chồng lấn reviewer giữa các nhà hàng; độ dày cụm | Bảng tìm lại nhóm giả lập (recall, precision, báo nhầm) qua nhiều seed | `src/eval/synthetic_injection.py`, `src/graph/pairs.py`; `scripts/evaluate_group_recovery.py` cần viết lại |

**Ranh giới để không trùng việc:** P4 lo **chiều thời gian** (đột biến theo ngày/tuần); P5 lo **chiều quan hệ** (ai review cùng ai, cùng nhà hàng nào). P3 xuất các bảng nhóm (`groups`, `group_members`, `group_products`, `group_reviews`) theo schema cố định trong `docs/schema.md`; P5 chỉ đọc các bảng đó để so sánh.

**Chỗ cần số liệu của nhánh khác ở bước 4** (chỉ để so sánh, không chặn việc tạo đặc trưng ở bước 3):

- P4 cần AP của P1 để so phương pháp không nhãn với baseline hành vi.
- P5 cần bảng nhóm của P3 để so cách nào tìm lại nhóm giả lập tốt hơn. Trong lúc chờ, P5 có thể dùng nhóm mẫu sinh từ `src/data/mock.py`.

**Lưu ý dữ liệu cho P3 và P5:** vì 82% user chỉ có 1–2 review, tìm nhóm user chỉ phủ được vài % review (hướng cũ: 1–4%). Vì vậy P3 lấy luật kết hợp và tổ hợp thuộc tính phổ biến làm trọng tâm (áp dụng cho mọi review), còn P5 nhìn từ phía nhà hàng (dữ liệu dày). Phần tìm nhóm vẫn giữ, nhưng phải ghi rõ độ phủ.

**Luật “bị lọc” không làm đặc trưng cho mô hình:** muốn tìm luật này phải có nhãn, nên nếu đưa vào mô hình thì đặc trưng của review Train chứa sẵn đáp án của chính nó. Luật “bị lọc” chỉ là kết quả phân tích ở bước 4; đặc trưng P3 đưa vào mô hình chỉ gồm loại không cần nhãn (tổ hợp phổ biến, nhóm).

## 7. Mô hình và đánh giá

**Hai mô hình riêng, train trên cùng bảng đặc trưng:**

|  | Logistic Regression | LightGBM |
| --- | --- | --- |
| Vai trò | Baseline, dùng để giải thích | Mô hình chính |
| Vì sao | Đơn giản, mỗi đặc trưng có một hệ số | Tiêu chuẩn cho dữ liệu bảng: nhanh với 354k dòng × 500+ cột, không cần chuẩn hóa, xử lý tốt cột phần lớn bằng 0, tự bắt quan hệ kết hợp, có độ quan trọng đặc trưng |

Không chọn SVM (chậm), Random Forest (thường kém hơn gradient boosting), Naive Bayes (chỉ hợp văn bản), học sâu (nặng, khó giải thích, không phải trọng tâm môn). XGBoost/CatBoost cũng được, chọn LightGBM vì nhanh và đã có code. Cả hai mô hình dùng `class_weight=balanced` do chỉ \~10% review bị lọc.

**Thang so sánh ở bước 5:**

| Mô hình | Đặc trưng | Trả lời câu hỏi |
| --- | --- | --- |
| M1 | P1 | Hành vi một mình đạt bao nhiêu |
| M2 | P1 + P2 | Văn bản có thêm gì |
| M3 | P1 + P2 + P3 | Tổ hợp thuộc tính phổ biến, nhóm có thêm gì |
| M4 | P1 + P2 + P3 + P4 | Bất thường theo thời gian có thêm gì |
| M5 | P1 + P2 + P3 + P4 + P5 | Quan hệ user–nhà hàng có thêm gì |

Vì thang cộng dồn phụ thuộc thứ tự thêm, làm thêm hai phép thử: **bỏ từng nhánh khỏi M5** (nhánh nào bỏ đi mà AP giảm thì nhánh đó có đóng góp riêng) và **P1 + từng nhánh** (P1+P3, P1+P4, P1+P5). Một đặc trưng giúp được cả hai mô hình mới là tín hiệu chắc.

**Metric:** AP là metric chính (hợp với dữ liệu lệch), kèm AUC. Báo khoảng tin cậy bằng bootstrap. F1 và Precision@K tính ở ngưỡng chọn trên Validation, không dùng ngưỡng cố định 0,5. Khi so giữa các vùng, so AP với tỷ lệ bị lọc của vùng đó.

## 8. Đối chiếu cũ và mới

### 8.1 Vai trò từng người

| Cũ | Cũ làm gì | Mới | Thay đổi |
| --- | --- | --- | --- |
| TV1 | Dữ liệu, snapshot, ghép pipeline, kiểm rò rỉ | P1 | Bỏ vai trò “chuyên ghép cho người khác”; lo tầng dữ liệu chung, khóa sớm, rồi có câu hỏi riêng về hành vi |
| TV2 | Giao dịch, FP-Growth, đồng đánh giá theo cặp | P3 | Thêm luật kết hợp làm trọng tâm để phủ mọi review |
| TV3 | Văn bản, TF-IDF, LSH, độ giống văn bản trong nhóm | P2 | Gần như giữ nguyên; bỏ phần bắt buộc phụ thuộc nhóm của TV2 |
| TV4 | Thời gian, chỉ số thời gian của nhóm, ablation, đo tốc độ | P4 | Đột biến theo nhà hàng + Isolation Forest, không phụ thuộc nhóm; chuyển sang Python; ablation thành việc chung ở bước 5 |
| TV5 | Chia tập, metric, B0/B1, giả lập, B4 | P1 + P4 + P5 | Tách ra: chia tập/metric về P1, Isolation Forest về P4, giả lập về P5 |
| (không có) |  | P5 | Mới: quan hệ user–nhà hàng nhìn từ phía nhà hàng + đánh giá giả lập |

### 8.2 Các mặt khác

| Mặt | Cũ | Mới |
| --- | --- | --- |
| Câu hỏi | Ngầm: thêm đặc trưng nhóm có tốt hơn không | Viết rõ ở mục 3 |
| Dữ liệu chính | 67k tự cắt, thiên lệch, gọi là “cỡ YelpChi” | YelpNYC 354k + vùng khác để kiểm tra thêm |
| Nguồn dữ liệu | Không ghi | Ghi nguồn, ngày tải, mã băm, trích dẫn |
| Ý nghĩa nhãn | Coi như giả/thật | Quyết định của bộ lọc Yelp |
| Phụ thuộc | TV3, TV4 phụ thuộc nhóm TV2; một người trễ là cả nhóm kẹt | Chỉ phụ thuộc tầng dữ liệu chung, khóa từ đầu |
| Kết quả | Một bảng B0–B3 chênh nhau 0,01 AP | 5 kết quả riêng + 1 bảng ghép |
| Đánh giá | Một lần chia, không khoảng tin cậy, F1 ở 0,5 | AP + khoảng tin cậy, ngưỡng chọn trên Validation |
| Giả lập | 8 nhóm, chọn ngưỡng trên chính tập báo cáo | Hàng trăm nhóm, nhiều seed, chọn ngưỡng và báo cáo trên seed khác nhau |
| Ngôn ngữ | Python + Node.js | Chỉ Python |
| Mã nguồn | 5 thư mục code, 2 thư mục config | 1 package, 1 thư mục config |
| Tài liệu | Theo tên người và giai đoạn | Theo chủ đề |

## 9. Quy tắc chung cho cả nhóm

1. **Chỉ dùng dữ liệu quá khứ.** Đặc trưng của một review chỉ được tính từ dữ liệu tới hết tuần của review đó. Ví dụ: user viết review đầu tiên ngày 01/03/2012 thì “số review của user” là 1, dù tới 2015 người đó có 20 review. Tìm nhóm user chạy theo từng tuần trên dữ liệu đã có tới tuần đó; TF-IDF, Isolation Forest và tổ hợp phổ biến chỉ fit trên Train rồi áp dụng cho cả ba tập. Dùng lại `src/data/snapshot.py` và `src/data/leakcheck.py`.
2. **Test chỉ chạy một lần** ở bước 6. Mọi việc chọn tham số chỉ làm trên Train/Validation.
3. **Báo cáo mọi kết quả đã định trước**, kể cả kết quả âm tính và kết quả vùng khác.
4. **Viết đúng ý nghĩa nhãn:** “bị bộ lọc Yelp ẩn”, không phải “giả”.
5. Mỗi phần trong báo cáo theo mẫu: câu hỏi → phương pháp → kết quả → giới hạn.

## 10. Cấu trúc thư mục

```
src/
  data/        đọc dữ liệu, schema, chia tập, snapshot, kiểm rò rỉ   (P1)
  behavior/    P1
  text/        P2
  patterns/    P3
  anomaly/     P4
  graph/       P5
  eval/        metric, khoảng tin cậy, giả lập, ghép bước 5
scripts/       make_yelpnyc.py (bước 1), make_split.py (bước 2), script chạy các bước sau
tests/         test của mọi nhánh
configs/       một thư mục duy nhất
data/          dữ liệu, không commit
reports/       báo cáo chất lượng dữ liệu
results/       bảng số liệu cuối, được commit (chưa tạo)
docs/          data.md, schema.md, snapshot.md; sẽ thêm method.md, results.md, limitations.md
```

Code cũ không dùng nữa đã xóa khỏi repo, không giữ thư mục `legacy/`; cần thì lấy lại từ commit `0eebc06`.

Nhánh git đặt theo phần (`part1-behavior`, `part3-patterns`…), không theo tên người.

## 11. Lộ trình

1. **Khóa nền** (P1, **đã xong**, chỉ còn thiếu nơi tải và ngày tải dữ liệu): tạo bộ NYC chính, bộ phát triển, phần ngoài NYC; khóa `split.parquet`; dựng khung thư mục mới.
2. **Làm song song 5 nhánh** (bước 3 và 4) trên bộ phát triển, rồi chạy chính thức trên NYC đầy đủ.
3. **Ghép và kiểm chứng** (bước 5) trên Validation.
4. **Test** (bước 6): Test NYC, rồi vùng khác nếu kịp.
5. **Báo cáo và slide:** mỗi người viết phần của mình; P1 tổng hợp.

**Việc làm ngay:** P1 điền nơi tải, ngày tải vào `docs/data.md`, đưa code lên git và gửi `data/interim/` cho nhóm; mỗi người mở nhánh git theo phần và bắt đầu bước 3 trên bộ phát triển.
