# P2: Văn bản

Số liệu tính trên YelpNYC, train trên Train, chấm trên Validation (54.786 review, 9,58% bị lọc). Phần này không dùng Test.
Tạo lại: `python scripts/make_features.py behavior`, `python scripts/make_features.py text`, rồi `python scripts/analyze_text.py`.
Bảng đầy đủ: `results/text_*.csv`.

## Câu hỏi

Văn bản có thêm thông tin ngoài hành vi không? Review gần trùng có hay bị lọc hơn không?

## Phương pháp

**120 đặc trưng**, không dùng nhãn, chia ba nhóm:

| Nhóm | Số cột | Cách tính |
|---|---|---|
| Phong cách | 16 | Độ dài, dấu câu, chữ hoa, chữ số, từ phủ định, ngôi xưng. Chỉ đọc chính review đó |
| Gần trùng | 4 | Độ giống cao nhất và số review giống, so với mọi review đã có tới hết tuần |
| Nội dung | 100 | TF-IDF 20.000 từ và cặp từ, nén còn 100 chiều bằng SVD. Chỉ fit trên Train |

- **Gần trùng:** cắt mỗi review thành các cụm 3 từ liên tiếp. Độ giống Jaccard bằng số cụm chung chia cho tổng số cụm khác nhau
  của hai review. So mọi cặp trong 354 nghìn review là hơn 60 tỷ phép so, nên dùng MinHash/LSH để chọn ra cặp đáng ngờ rồi
  mới tính Jaccard chính xác. Giữ các cặp từ 0,5 trở lên. Review quá ngắn (dưới 3 cụm) để trống.
- **Chọn 100 chiều SVD** chỉ bằng dữ liệu Train (80% đầu để train, 20% cuối để so), không dùng Validation.
- Mô hình và khoảng tin cậy giống P1. Chênh lệch AP so với P1 tính theo cặp trên cùng các lần lấy mẫu.

## Kết quả: review gần trùng

**Review chép lại bị lọc nhiều hơn hẳn, nhưng rất hiếm.** Trên Validation, 204 review (0,4%) giống một review đã có từ 0,5 trở lên.

| Độ giống cao nhất với một review đã có | Train: số review | Train: bị lọc | Validation: số review | Validation: bị lọc |
|---|---|---|---|---|
| dưới 0,5 | 244.334 | 10,2% | 53.964 | 9,2% |
| 0,5–0,7 | 165 | 40,0% | 61 | 49,2% |
| 0,7–0,9 | 86 | 60,5% | 36 | 63,9% |
| 0,9–1 | 51 | 64,7% | 12 | 83,3% |
| trùng hẳn | 153 | 57,5% | 95 | 68,4% |
| quá ngắn để so | 2.481 | 28,3% | 618 | 28,8% |

Review ngắn vừa dễ trùng tình cờ vừa hay bị lọc, nên phải so trong từng khoảng độ dài (Train và Validation):

| Độ dài | Giống review của user khác | Review còn lại |
|---|---|---|
| tới 10 từ | 29,9% (174 review) | 23,3% |
| 11–25 từ | 57,6% (33) | 17,3% |
| 26–50 từ | 62,3% (53) | 14,1% |
| trên 50 từ | **71,7% (332)** | 7,9% |

- **Câu càng dài mà vẫn trùng thì càng đáng ngờ.** Câu ngắn như "Good food and good wine!" trùng nhau là chuyện bình thường, và bảy
  cụm lớn nhất (từ 6 review) toàn là những câu kiểu này, chỉ 28% bị lọc.
- **Không phải chỉ vì tài khoản mới.** Ở user có từ 10 review, bản sao của người khác bị lọc 62/76, review thường chỉ 1,4%. Riêng
  một tài khoản chiếm 24 trong 76 review này; tính trung bình theo từng user (40 user) thì tỷ lệ là 69%.
- Tương tự, 332 review dài trên 50 từ là của 220 user, trung bình theo từng user có 67% bị lọc.

## Kết quả: văn bản có thêm gì ngoài hành vi

**Có.** Ghép văn bản vào hành vi, AP của LightGBM tăng từ 0,188 lên 0,240. Cả hai mô hình đều tăng và khoảng tin cậy của mức tăng
không chứa 0, nên đây là tín hiệu chắc.

| Đặc trưng | LR: AP | LightGBM: AP (95%) | LightGBM: AUC | Chênh AP so với P1 (LightGBM) |
|---|---|---|---|---|
| P1 hành vi | 0,166 | 0,188 (0,180–0,196) | 0,723 | |
| P2 văn bản | 0,217 | 0,221 (0,209–0,234) | 0,712 | +0,033 (0,020 đến 0,046) |
| **P1 + P2** | **0,232** | **0,240 (0,229–0,252)** | **0,757** | **+0,053 (0,044 đến 0,061)** |

- **Chỉ văn bản có AP cao hơn chỉ hành vi**, dù AUC thấp hơn một chút (0,712 so với 0,723): văn bản xếp đúng hơn ở nhóm đáng ngờ
  nhất, hành vi xếp đều hơn trên toàn bộ.
- **Cả ba nhóm đặc trưng đều giúp P1:** phong cách +0,028, gần trùng +0,026, nội dung +0,030.
- **Mức tăng của nhóm gần trùng không chỉ đến từ bản sao.** Riêng cờ "quá ngắn để so" đã cho +0,010. Bỏ cờ đó đi, phần còn lại
  cho +0,019.
- **Văn bản giúp đúng chỗ hành vi bí.** Ở user chỉ có 1 review, AP tăng từ 0,196 lên 0,250 và AUC từ 0,594 lên 0,658. Ở user có từ
  10 review, AP không tăng (0,529 và 0,513).

## Kết quả: review bị lọc viết khác thế nào

- **Ngắn hơn:** trung bình 86 từ, review hiển thị 129 từ. Độ dài là đặc trưng phong cách phân biệt tốt nhất.
- **Chấm than dày hơn:** 0,24 so với 0,16 dấu mỗi câu, nhưng tự nó phân biệt rất yếu (AUC 0,516).
- **Chữ hoa và ngôi xưng gần như không khác** (AUC 0,46–0,50). Đây là kết quả âm tính.
- **Từ ngữ:** phía bị lọc nói chung chung hoặc gay gắt (food, staff, rude, manager, worst, best). Phía hiển thị nói chi tiết món ăn
  và dè dặt hơn (pork, brunch, sauce, dumplings, pretty, definitely, probably).

## Phân tích lỗi

Lấy số review bị gắn cờ bằng đúng số review bị lọc trên Validation (5.251 review):

- **Bắt đúng 1.424 (27%).** 85% trong số này là của user chỉ có 1 review.
- **Báo nhầm 3.827.** 93% là của user chỉ có 1 review, viết ngắn (trung bình 71 từ). Mô hình gần như coi "người mới, viết ngắn" là
  đáng ngờ, nên oan cho người dùng mới bình thường.
- **Bỏ sót hẳn 885** (bị lọc nhưng nằm ở nửa ít đáng ngờ). Chỉ 7% là của user có 1 review; trung bình user đã
  hoạt động 243 ngày, có 8 review và viết đầy đủ. Đặc trưng P1 và P2 chưa nhận ra vì sao các review này bị lọc.

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng review giả. Trùng văn bản cũng có thể do một người đăng lại bằng
  tài khoản khác.
- 100 chiều SVD không đọc được ý nghĩa từng chiều. Bảng từ ngữ ở trên lấy từ một mô hình LR riêng trên TF-IDF.
- LSH có thể sót khoảng 13% số cặp có độ giống sát 0,5. Từ 0,7 trở lên gần như không sót.
- Mô hình yếu dần theo thời gian ([behavior.md](behavior.md)). Trên Test, AUC của P1 + P2 giảm nhẹ (0,757 xuống 0,752), còn mức tăng nhờ
  văn bản vẫn giữ được (+0,069 AP, [test.md](test.md)).
