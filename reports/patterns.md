# P3: Luật kết hợp và tập phổ biến

Số liệu tính trên YelpNYC. Luật và tổ hợp phổ biến tìm trên Train (247.270 review, 10,5% bị lọc), kiểm lại trên Validation
(54.786 review, 9,58% bị lọc). Phần này không dùng Test. Tạo lại: `python scripts/make_features.py behavior`,
`python scripts/make_features.py patterns`, rồi `python scripts/analyze_patterns.py`. Bảng đầy đủ: `results/patterns_*.csv`.

## Câu hỏi

Tổ hợp thuộc tính nào dẫn tới "bị lọc" với độ tin cậy cao? Nhóm user hay review cùng nhau có bị lọc nhiều hơn không?

## Phương pháp

**Mỗi review là một giỏ hàng gồm 11 mục**, mỗi mục là một thuộc tính đã chia khoảng: số sao, số review và tuổi của user, số review
user viết trong ngày, thói quen chấm cực đoan, số review và tuổi của nhà hàng, độ lệch so với điểm trung bình của nhà hàng, độ dài,
số dấu chấm than, ngày trong tuần hay cuối tuần. Các mốc chia là số tròn, chọn mà không nhìn nhãn. Mọi số đo chỉ nhìn tới hết tuần
của review.

| Phần | Dùng nhãn? | Cách làm | Dùng để |
|---|---|---|---|
| Tổ hợp phổ biến | Không | FP-Growth trên Train, support từ 5%, bỏ tổ hợp thừa: còn 1.646 tổ hợp | 6 cột `pat_*` |
| Nhóm user | Không | Từ 2 user trở lên cùng review ít nhất 3 lần, mỗi lần là cùng nhà hàng trong cùng cửa sổ 28 ngày. Tìm lại mỗi tuần | 5 cột `fpg_*` và bảng nhóm cho P5 |
| Luật "X ⇒ bị lọc" | Có | FP-Growth trên Train, ít nhất 250 review bị lọc, tối đa 5 điều kiện | Chỉ phân tích, không vào mô hình |

- **Confidence** của luật là tỷ lệ bị lọc trong các review khớp luật. **Lift** là confidence chia cho tỷ lệ bị lọc chung.
- **Bỏ luật thừa:** luật dài chỉ được giữ khi confidence hơn mọi luật ngắn nằm trong nó ít nhất 1 điểm phần trăm. Từ 21.312 luật
  còn 443.
- Khoảng tin cậy 95% của luật lấy mẫu lại theo user. Với nhóm, lấy mẫu lại theo cụm user nối với nhau qua nhóm.

## Kết quả: luật dẫn tới "bị lọc"

**1. Ba mươi luật mạnh nhất trên Train đều có "1 sao" đi cùng "user mới".** Ghép thêm "nhà hàng ít review" thì mạnh nhất.

| Luật ⇒ bị lọc | Train: số review | Train: confidence | Validation: số review | Validation: confidence (95%) | Validation: lift |
|---|---|---|---|---|---|
| 1 sao | 9.104 | 29,5% | 2.399 | 16,8% | 1,8 |
| 1 sao + user có 1 review | 6.025 | 39,4% | 1.566 | 20,8% (18,8–22,8) | 2,2 |
| **1 sao + user có 1 review + nhà hàng tới 50 review** | 703 | **47,5%** | 109 | **30,3% (21,1–39,5)** | 3,2 |
| 1 sao + ngày đầu của user + nhà hàng tới 6 tháng tuổi | 618 | 47,4% | 123 | 30,9% (22,8–39,0) | 3,2 |

**2. Hai đến ba điều kiện là đủ.** Luật tốt nhất có 1, 2, 3 điều kiện đạt 29%, 39%, 48% trên Train. Lên 4 và 5 điều kiện thì không
hơn nữa (43% và 43%), và trên Validation còn thấp hơn (22% và 16%, so với 30% của luật 3 điều kiện).

**3. Hướng của luật giữ được, độ mạnh thì không.** 97% trong 443 luật vẫn có lift trên 1 ở Validation, nhưng lift trung vị giảm từ
2,6 xuống 1,7. Không phải chỉ do khớp quá mức: tỷ lệ bị lọc của review 1 sao giảm dần từ lâu, ngay trong Train.

| Tỷ lệ bị lọc theo năm | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 (tới 20/07) |
|---|---|---|---|---|---|---|
| Mọi review | 9,8% | 9,9% | 11,7% | 11,0% | 10,8% | 9,6% |
| 1 sao | 38,1% | 33,1% | 33,5% | 30,2% | 24,1% | 16,7% |
| 1 sao + user có 1 review | 50,8% | 47,0% | 44,1% | 39,7% | 31,7% | 20,8% |
| User ngày đầu + tới 25 từ + nhà hàng trên 1.000 review | | 19,4% | 25,0% | 25,2% | 33,3% | 31,2% |

**4. Có một kiểu luật không yếu đi: user mới viết rất ngắn cho nhà hàng rất đông.** "User trong ngày đầu + tới 25 từ + nhà hàng trên
1.000 review" bị lọc 29% trên Train và 31% trên Validation (1.582 review, 61 nhà hàng, nhà hàng nhiều nhất chỉ chiếm 14%). Luật này
không cần số sao. Trong các luật khớp từ 100 review Validation trở lên, tám luật mạnh nhất đều là biến thể của nó. Đây là điều nhận
ra sau khi xem Validation, nên chỉ là gợi ý. Bước 6 chỉ chấm mô hình,
không kiểm luật trên Test.

**5. Chiều ngược lại rất chắc chắn.** User có từ 10 review và hoạt động trên 1 năm được hiển thị 99,7% trên Train và 99,4% trên
Validation. Riêng "tuổi user trên 1 năm" đã đạt 99,0% và 98,7%.

## Kết quả: nhóm user hay review cùng nhau

Tính tới cuối Validation có **932 nhóm, 1.196 user**, 94% là cặp 2 user. **Độ phủ rất thấp:** 0,8% review khi chấm ngay cuối tuần,
1,8% khi nhìn lại toàn bộ lịch sử.

**1. Nhìn thô thì nhóm bị lọc ít hơn, so đúng đối tượng thì nhiều hơn gấp gần ba.** Muốn vào nhóm phải có từ 3 review, mà user viết
nhiều vốn ít bị lọc. Vì vậy phải so với user ngoài nhóm có cùng mức hoạt động.

| Cách xác định nhóm | Tập | Review trong nhóm | Bị lọc trong nhóm (95%) | Ngoài nhóm, mọi user | Ngoài nhóm, cùng mức hoạt động |
|---|---|---|---|---|---|
| Chấm ngay cuối tuần | Train | 1.919 | 4,6% (3,2–7,6) | 10,5% | 2,1% |
| Chấm ngay cuối tuần | Validation | 369 | 17,3% (10,8–23,9) | 9,5% | 4,4% |
| Nhìn lại cuối Validation | Cả hai | 5.401 | **5,9% (4,8–8,1)** | 10,4% | **2,1%** |

**2. Chênh lệch rõ nhất ở user ít hoạt động.** User có 5–9 review: 10,5% trong nhóm, 2,9% ngoài nhóm. User có trên 50 review: 1,1% và
0,4%, khoảng tin cậy chồng lên nhau.

**3. Phần lớn nhóm là bình thường.** 810 trong 932 nhóm có mọi review được hiển thị, chỉ 11 nhóm bị lọc hết. Nhóm từ 4 user trở lên
bị lọc nhiều hơn (31 trong 156 review), nhưng chỉ có 11 nhóm nên chưa kết luận được. Cặp cùng review từ 6 lần trở lên lại chỉ bị lọc
1,5%, giống bạn bè hay đi ăn cùng nhau.

**4. Kết luận không phụ thuộc cách định nghĩa nhóm.** Đổi cửa sổ 7, 28, 90 ngày và số lần 2, 3, 4: cả 9 cách đều cho tỷ lệ trong nhóm
cao hơn user cùng mức hoạt động từ 1,5 đến 3,7 lần. Cách dùng chính (28 ngày, 3 lần) đã chốt trước khi thử.

## Kết quả: đặc trưng P3 có giúp mô hình không

**Chưa thấy, đây là kết quả âm tính.** Ghép P3 vào P1, AP gần như không đổi ở cả hai mô hình, khoảng tin cậy của mức tăng chứa 0.

| Đặc trưng | LR: AP | LightGBM: AP (95%) | LightGBM: AUC | Chênh AP so với P1 (LightGBM) |
|---|---|---|---|---|
| P1 hành vi (23 cột) | 0,166 | 0,188 (0,180–0,196) | 0,723 | |
| P3 (11 cột) | 0,148 | 0,166 (0,160–0,173) | 0,695 | −0,021 (−0,026 đến −0,017) |
| **P1 + P3** | 0,167 | **0,189 (0,181–0,197)** | 0,723 | **+0,001 (−0,001 đến +0,002)** |
| P1 + chỉ tổ hợp phổ biến | 0,167 | 0,188 (0,180–0,196) | 0,725 | +0,000 (−0,001 đến +0,002) |
| P1 + chỉ nhóm | 0,166 | 0,187 (0,180–0,195) | 0,722 | −0,001 (−0,002 đến +0,000) |

- **Tổ hợp phổ biến:** phần lớn thuộc tính lấy từ P1, mà LightGBM đã tự ghép các thuộc tính với nhau. P3 chỉ nói lại điều đó ngắn gọn
  hơn: 11 cột, không dùng nhãn khi tạo, giữ được phần lớn sức đoán của P1.
- **Nhóm:** tín hiệu có thật nhưng chỉ chạm tới 0,8% review nên không kéo được AP chung.
- **Để đối chiếu,** chấm mỗi review bằng confidence của luật mạnh nhất mà nó khớp đạt AP 0,162, gần bằng LR của P1 (0,166). Luật dễ
  đọc hơn mô hình mà không thua LR nhiều.

Khi đã có cả văn bản, P3 cũng không giúp LightGBM: M3 so với M2 chênh −0,0014 AP trên Validation và +0,0005 trên Test, khoảng tin cậy đều
chứa 0 ([models.md](models.md), [test.md](test.md)).

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp. Luật cho biết review nào hay bị ẩn, không cho biết vì sao và không chứng minh review giả.
- Các luật mạnh nhất chồng lên nhau nhiều, nên đọc 443 luật như vài kiểu lặp lại, không phải 443 phát hiện riêng.
- Luật 3 điều kiện mạnh nhất chỉ khớp 109 review Validation, nên khoảng tin cậy rộng.
- Mốc chia khoảng do người chọn. Chia khác đi thì con số từng luật sẽ khác.
- Cửa sổ 28 ngày cố định: hai user review cách nhau vài ngày nhưng rơi vào hai cửa sổ liền nhau thì không được tính là cùng lúc.
- Hai người cùng thích những nhà hàng nổi tiếng cũng tạo thành nhóm. P5 kiểm phần này bằng nhóm giả lập.
- Vì tỷ lệ bị lọc của review 1 sao còn đang giảm, luật có "1 sao" có thể còn yếu hơn ở dữ liệu mới hơn. Chưa kiểm trên Test.
