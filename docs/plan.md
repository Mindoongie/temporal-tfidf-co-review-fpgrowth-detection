# Kế hoạch: khai phá review bị bộ lọc Yelp ẩn

**Trạng thái: chốt ngày 20/12/2026, đã làm xong cả 6 bước.** File này ghi câu hỏi, dữ liệu, pipeline, năm nhánh và cách đánh giá. Phép
thử "P1+P2 + từng nhánh" ở mục 6 được bổ sung sau ngày chốt, trước khi chạy bước 5. Kết quả nằm ở `reports/`, tóm tắt ở [README](../README.md).

## 1. Câu hỏi chung

**"Những review bị bộ lọc Yelp ẩn đi khác review bình thường ở điểm nào, nhìn từ năm góc khai phá: hành vi, văn bản, luật kết hợp
và tập phổ biến, bất thường theo thời gian, và quan hệ user–nhà hàng? Ghép các góc đó lại có đoán tốt hơn không?"**

Kết quả âm tính (một góc không giúp được) vẫn là phát hiện hợp lệ và được báo cáo thẳng.

## 2. Bối cảnh dữ liệu

### 2.1 Nguồn

Nhóm dùng `Yelp-Dataset.zip`, một bản phân phối lại của YelpZip và YelpNYC (Rayana & Akoglu, 2015). Trong báo cáo gọi là "YelpNYC /
YelpZip (bản phân phối lại)". Quy mô của bản chính thức, để đối chiếu:

| Bộ chính thức | Phạm vi | Review | User | Nhà hàng | Tỷ lệ bị lọc |
| --- | --- | --- | --- | --- | --- |
| YelpNYC | Nhà hàng ở New York | 359.052 | 160.225 | 923 | 10,27% |
| YelpZip | Nhà hàng ở NY, NJ, PA, CT, VT (chứa gần trọn YelpNYC) | 608.598 | 260.277 | 5.044 | \~13% |

Bản của nhóm có 608.458 review, và phần NYC tách ra có tỷ lệ bị lọc 10,27%, khớp bản chính thức. Mã băm, trích dẫn và việc còn thiếu
(nơi tải, ngày tải) ghi ở [data.md](data.md).

Hai bộ khác hay bị nhầm và không dùng được: YelpChi là dữ liệu Chicago, không nằm trong YelpZip; Yelp Open Dataset không có nhãn.

### 2.2 Nhãn có nghĩa là gì

Nhãn là quyết định của **bộ lọc tự động của Yelp**: review bị chuyển vào mục "not recommended" (bị ẩn, không tính vào số sao) = 1,
review được hiển thị = 0. Không có người xác nhận review nào thật sự giả. Bộ lọc dựa nhiều vào hành vi tài khoản. Trên Train và
Validation, review của user chỉ có 1 review bị lọc 23%, của user có từ 10 review trở lên chỉ 1,6%; review 1 sao bị lọc 27%, review
3–4 sao khoảng 7–8%.

Hệ quả: trong báo cáo viết "review bị bộ lọc Yelp ẩn", không viết "review giả"; và mọi đặc trưng khác phải chứng minh được mình vượt
qua baseline hành vi.

### 2.3 Đặc điểm cần nhớ khi thiết kế đặc trưng

- Chỉ có 6 thông tin gốc: user, nhà hàng, số sao, **ngày** (không có giờ), văn bản, nhãn.
- Ở NYC, **82% user chỉ viết 1–2 review** và viết 44% số review. Tìm nhóm user vì vậy chỉ phủ được rất ít review.
- Nhà hàng thì dày dữ liệu: trung bình \~390 review mỗi nơi.

## 3. Các bộ dữ liệu

| Vai trò | Dữ liệu | Dùng để làm gì |
| --- | --- | --- |
| **Bộ chính** | YelpNYC, 914 nhà hàng, 354.363 review (`data/interim/yelpnyc/`) | Mọi việc khai phá, train, chọn tham số và Test chính |
| Chia theo thời gian (đã khóa) | Train 69,8%, tới 29/12/2013 / Validation 15,5%, tới 20/07/2014 / **Test NYC 14,8%, tới 07/01/2015** | Test NYC là **kết quả chính**, chạy một lần ở cuối |
| **Bộ kiểm tra thêm** | Phần YelpZip ngoài NYC, 4.130 nhà hàng, 254.095 review (`data/interim/yelpzip_other/`) | Chạy pipeline đã chốt một lần, không chỉnh gì, để xem kết quả có giữ được ở vùng khác không |
| **Bộ phát triển** | 80 nhà hàng chọn ngẫu nhiên từ YelpNYC, chỉ Train và Validation, 34.841 review (`data/interim/yelpnyc_dev/`) | Viết code và thử nhanh; không rút kết luận vì lịch sử user bị thiếu |

Với bộ kiểm tra thêm: đặc trưng chỉ tính trên dữ liệu vùng đó; ghi % user trùng với NYC (12,3%); so AP theo tỷ lệ bị lọc của từng vùng
(NYC \~10%, vùng khác 17,3%). **Luôn báo cáo cả Test NYC và vùng khác**, không chọn bộ để báo sau khi thấy kết quả.

## 4. Pipeline

```
Yelp-Dataset.zip
   │  Bước 1: Tách & chuẩn hóa
   ▼
yelpnyc/reviews.parquet  (+ yelpzip_other/reviews.parquet)
   │  Bước 2: Chia theo thời gian & mốc tuần
   ▼
yelpnyc/split.parquet   [Train 70% | Val 15% | Test 15% mới nhất]
   │  Bước 3: 5 nhánh tạo đặc trưng, song song, KHÔNG dùng nhãn
   ├─ P1 Hành vi              → feat_behavior.parquet
   ├─ P2 Văn bản              → feat_text.parquet
   ├─ P3 Luật kết hợp, tập phổ biến → feat_patterns.parquet + 4 bảng nhóm
   ├─ P4 Bất thường/thời gian → feat_anomaly.parquet
   └─ P5 Quan hệ/đồ thị       → feat_graph.parquet + đánh giá giả lập
   │  Bước 4: Mỗi nhánh phân tích riêng
   │  Bước 5: Ghép theo review_id → LR + LightGBM → so sánh trên Validation
   ▼
   Bước 6: Test NYC một lần + vùng khác một lần
```

| Bước | Script | Dùng nhãn? | Kết quả |
| --- | --- | --- | --- |
| 1. Tách và chuẩn hóa | `make_yelpnyc.py` | Giữ lại, không dùng | `reviews.parquet`, [data_quality_yelpnyc.md](../reports/data_quality_yelpnyc.md) |
| 2. Chia tập, mốc tuần | `make_split.py` | Không | `split.parquet`, bộ phát triển |
| 3. Tạo đặc trưng | `make_features.py`, `make_graph_features.py` | Không | 5 file `feat_*.parquet` |
| 4. Phân tích riêng | `analyze_*.py`, `evaluate_group_recovery.py`, `rank_restaurant_groups.py` | Có, chỉ để đối chiếu, trên Train/Validation | Báo cáo của từng nhánh |
| 5. Ghép, so sánh | `compare_models.py` | Có, train trên Train, chấm trên Validation | [models.md](../reports/models.md) |
| 6. Chấm cuối | `evaluate_test.py`, `evaluate_other_region.py` | Có, để chấm, một lần | [test.md](../reports/test.md), [other_region.md](../reports/other_region.md) |

- **Bước 1:** tách 914 nhà hàng NYC và phần còn lại; chuẩn hóa về các cột `review_id, user_id, product_id, timestamp, rating, text,
  label` (kèm `label_raw`, `dataset` để truy vết).
- **Bước 2:** chia theo thời gian 70/15/15, cắt ở ranh giới tuần; gắn mỗi review vào một tuần (`snapshot_id`, Chủ nhật cuối tuần).
  Sau bước này không ai tự chia lại.
- **Bước 3:** mỗi nhánh đọc bằng `load_reviews()` (không có nhãn) và lưu bằng `save_features()`, đủ mọi review. Không nhánh nào chờ
  nhánh nào. P1, P2 tính trực tiếp từ dữ liệu; P3, P4, P5 là đặc trưng do thuật toán khai phá không giám sát tạo ra.
- **Bước 4:** mỗi nhánh trả lời câu hỏi riêng. **Không loại nhánh nào ở bước này.**
- **Bước 5:** nơi quyết định nhánh nào thực sự giúp mô hình.
- **Bước 6:** cấu hình đã chốt, chạy một lần trên mỗi bộ, báo cả hai.

## 5. Năm nhánh

| Nhánh | Kỹ thuật khai phá | Câu hỏi riêng | Đặc trưng | Báo cáo |
| --- | --- | --- | --- | --- |
| **P1 Hành vi** (kiêm tầng dữ liệu chung) | Tiền xử lý, EDA, phân lớp | Chỉ với hành vi và số sao, đoán được bộ lọc Yelp tới đâu? Đặc trưng nào quan trọng nhất? | 23 cột: lịch sử user, số sao, lịch sử nhà hàng | [behavior.md](../reports/behavior.md) |
| **P2 Văn bản** | TF-IDF/n-gram và SVD, đặc trưng phong cách, MinHash/LSH | Văn bản có thêm thông tin ngoài hành vi không? Review gần trùng có hay bị lọc hơn không? | 120 cột: phong cách, độ giống review đã có, 100 chiều nội dung | [text.md](../reports/text.md) |
| **P3 Luật kết hợp và tập phổ biến** | FP-Growth trên thuộc tính rời rạc; tập phổ biến đóng (LCM) để tìm nhóm user | Tổ hợp thuộc tính nào dẫn tới "bị lọc"? Nhóm user hay review cùng nhau có bị lọc nhiều hơn không? | 11 cột: tổ hợp phổ biến mà review khớp, nhóm mà user thuộc về | [patterns.md](../reports/patterns.md) |
| **P4 Bất thường và thời gian** | Phát hiện đột biến theo nhà hàng; Isolation Forest, LOF | Các đợt tăng review đột ngột có chứa nhiều review bị lọc không? Phương pháp không nhãn bắt được bao nhiêu? | 24 cột: đột biến 7/30 ngày, tốc độ của user, điểm bất thường | [anomaly.md](../reports/anomaly.md) |
| **P5 Quan hệ user–nhà hàng** | Đồ thị hai phía nhìn từ phía nhà hàng; bơm nhóm cấu kết giả lập | Nhà hàng nào đang bị bơm review? So với cách tìm nhóm của P3, cách nào tìm lại nhóm giả lập tốt hơn và ít báo nhầm đợt tăng hợp lệ hơn? | 7 cột: reviewer mới, mức chồng lấn reviewer, độ dày cụm | [restaurant_group_recovery.md](../reports/restaurant_group_recovery.md), [restaurant_group_ranking.md](../reports/restaurant_group_ranking.md) |

**Ranh giới giữa các nhánh:**

- P4 lo **chiều thời gian** (đột biến theo ngày/tuần); P5 lo **chiều quan hệ** (ai review cùng ai, cùng nhà hàng nào).
- P3 lấy luật kết hợp và tổ hợp thuộc tính phổ biến làm trọng tâm vì áp dụng được cho mọi review. Phần tìm nhóm user phải ghi rõ độ phủ.
- P5 nhìn từ phía nhà hàng vì phía đó dày dữ liệu.
- Chỉ ở bước 4 mới có so sánh chéo: P4 so với AP của P1, P5 so với cách tìm nhóm của P3.

**Luật dẫn tới "bị lọc" không làm đặc trưng cho mô hình.** Muốn tìm luật này phải có nhãn, nên nếu đưa vào mô hình thì đặc trưng của
review Train chứa sẵn đáp án của chính nó. Đặc trưng P3 chỉ gồm loại không cần nhãn.

## 6. Mô hình và đánh giá

**Hai mô hình, train trên cùng bảng đặc trưng:**

|  | Logistic Regression | LightGBM |
| --- | --- | --- |
| Vai trò | Baseline, dùng để giải thích | Mô hình chính |
| Vì sao | Đơn giản, mỗi đặc trưng có một hệ số | Nhanh với 354k dòng, không cần chuẩn hóa, nhận thẳng giá trị thiếu, tự bắt quan hệ kết hợp, có độ quan trọng đặc trưng |

Cả hai dùng `class_weight=balanced` do chỉ \~10% review bị lọc. Không chọn SVM (chậm), Random Forest (thường kém hơn gradient boosting),
Naive Bayes (chỉ hợp văn bản), học sâu (nặng, khó giải thích, không phải trọng tâm môn).

**Thang so sánh:**

| Mô hình | Đặc trưng | Trả lời câu hỏi |
| --- | --- | --- |
| M1 | P1 | Hành vi một mình đạt bao nhiêu |
| M2 | P1 + P2 | Văn bản có thêm gì |
| M3 | P1 + P2 + P3 | Tổ hợp thuộc tính phổ biến, nhóm có thêm gì |
| M4 | P1 + P2 + P3 + P4 | Bất thường theo thời gian có thêm gì |
| M5 | P1 + P2 + P3 + P4 + P5 | Quan hệ user–nhà hàng có thêm gì |

Vì thang cộng dồn phụ thuộc thứ tự thêm, có thêm ba phép thử:

- **Bỏ từng nhánh khỏi M5:** bỏ đi mà AP giảm thì nhánh đó có đóng góp riêng.
- **P1 + từng nhánh:** nhánh đó thêm gì ngoài hành vi.
- **P1+P2 + từng nhánh:** nhánh đó còn thêm gì khi đã có cả văn bản.

Một nhánh giúp được **cả hai** mô hình mới là tín hiệu chắc.

**Metric:** AP là metric chính (hợp với dữ liệu lệch), kèm AUC và khoảng tin cậy bootstrap theo user. F1 tính ở ngưỡng chọn trên
Validation, không dùng ngưỡng cố định 0,5. Khi so giữa các vùng, đọc AP cùng tỷ lệ bị lọc của vùng đó.

## 7. Quy tắc chung

1. **Chỉ dùng dữ liệu quá khứ.** Đặc trưng của một review chỉ được tính từ dữ liệu tới hết tuần của review đó. Ví dụ: user viết review
   đầu tiên ngày 01/03/2012 thì "số review của user" là 1, dù tới 2015 người đó có 20 review. TF-IDF, Isolation Forest và tổ hợp phổ
   biến chỉ fit trên Train. Chi tiết ở [snapshot.md](snapshot.md).
2. **Test chỉ chạy một lần** ở bước 6. Mọi việc chọn tham số chỉ làm trên Train/Validation.
3. **Báo cáo mọi kết quả đã định trước**, kể cả kết quả âm tính và kết quả vùng khác.
4. **Viết đúng ý nghĩa nhãn:** "bị bộ lọc Yelp ẩn", không phải "giả".
5. Mỗi báo cáo theo mẫu: câu hỏi → phương pháp → kết quả → giới hạn.

## 8. Việc còn lại

- P1 điền nơi tải và ngày tải của `Yelp-Dataset.zip` vào [data.md](data.md).
- Báo cáo và slide: mỗi người viết phần của mình, P1 tổng hợp.
