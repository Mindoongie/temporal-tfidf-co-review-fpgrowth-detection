# Bước 6, kiểm tra thêm: vùng ngoài NYC

Mô hình học ở New York, đem chấm trên phần YelpZip ngoài NYC: 254.095 review, 4.130 nhà hàng, 17,3% bị lọc. Chấm một lần, không train
lại hay chỉnh gì theo vùng này. Script: `python scripts/evaluate_other_region.py` (`--reuse` để lập lại bảng).
Bảng đầy đủ: `results/other_region_*.csv`.

**Trả lời ngắn:** kết luận từ NYC giữ được. LightGBM M2 đạt **AP 0,428, AUC 0,804**. Văn bản vẫn là nhánh duy nhất giúp rõ, còn P3, P4, P5
không làm LightGBM tốt hơn. AP cao hơn NYC chủ yếu vì vùng này có nhiều review bị lọc hơn, **không** có nghĩa mô hình giỏi hơn ở đây.

## Chốt trước khi mở nhãn

- Mô hình, tham số và ngưỡng như Test NYC. Mô hình chính là LightGBM M2 (P1+P2), báo cáo đủ M1–M5.
- Lịch sử user, nhà hàng, nhóm và review gần trùng chỉ tính trong vùng này. TF-IDF/SVD, tổ hợp phổ biến, Isolation Forest và LOF fit trên
  Train NYC. Đã kiểm tra bản fit lại trùng với bản mà mô hình học.
- Kết quả chính là toàn bộ vùng. Hai lát cắt kèm theo: cùng thời kỳ với Test NYC (từ 21/07/2014), và user không có mặt ở NYC.

## Kết quả

**1. So với NYC (LightGBM).** AP phải đọc cùng tỷ lệ bị lọc, vì đoán bừa có AP bằng đúng tỷ lệ đó.

| Tập | Review | Bị lọc | M1: AP / AUC | M2: AP (95%) | M2: AUC (95%) | M2: AP so với đoán bừa |
|---|---|---|---|---|---|---|
| Test NYC | 52.307 | 10,0% | 0,182 / 0,699 | 0,251 (0,239–0,266) | 0,752 (0,738–0,765) | 2,5 lần |
| **Ngoài NYC, toàn bộ** | 254.095 | 17,3% | 0,385 / 0,773 | **0,428 (0,423–0,433)** | **0,804 (0,800–0,807)** | 2,5 lần |
| Ngoài NYC, cùng thời kỳ Test | 39.392 | 17,5% | 0,347 / 0,749 | 0,395 (0,382–0,408) | 0,782 (0,773–0,790) | 2,3 lần |
| Ngoài NYC, user không có ở NYC | 194.541 | 22,0% | 0,415 / 0,741 | 0,453 (0,448–0,458) | 0,771 (0,766–0,775) | 2,1 lần |

- So công bằng nhất với Test NYC là dòng *cùng thời kỳ*: phần lớn review của toàn vùng nằm trước 2014, lúc bộ lọc dễ đoán hơn.
- "Gấp mấy lần đoán bừa" có trần thấp hơn khi tỷ lệ bị lọc cao, nên chỉ dùng để tham khảo.

**2. Thêm từng nhánh (chênh AP so với bậc trước, toàn bộ vùng).** Dấu * là khoảng tin cậy không chứa 0.

| Thêm | LR | LightGBM | LightGBM trên Test NYC | LightGBM trên Validation NYC |
|---|---|---|---|---|
| **P2** | **+0,0371*** | **+0,0429*** (0,0396 đến 0,0462) | +0,0693* | +0,0526* |
| P3 | +0,0009* | +0,0005 | +0,0005 | −0,0014 |
| P4 | +0,0038* | +0,0009 | +0,0050* | +0,0006 |
| P5 | +0,0001 | −0,0003 | −0,0010 | +0,0001 |

- **P2** giúp ở cả hai mô hình, trên cả ba tập. Đây là kết luận chắc nhất của đề tài.
- **P4:** mức +0,005 của LightGBM trên Test NYC **không lặp lại** ở đây (+0,0009 toàn vùng, −0,0011 cùng thời kỳ, đều không khác 0). P4 chỉ
  giúp LR, ổn định khoảng +0,003 đến +0,004 trên cả ba tập.
- **P3, P5** không giúp LightGBM ở tập nào. P3 giúp LR rất ít (dưới 0,003), và không giúp trên Validation.

**3. AUC cao hơn chủ yếu do khác biệt giữa các nhóm user, không hẳn do phân biệt giỏi hơn trong từng nhóm.** M2, AP / AUC:

| User có | Ngoài NYC: bị lọc | Ngoài NYC: M2 | Test NYC: bị lọc | Test NYC: M2 |
|---|---|---|---|---|
| 1 review | 30,4% | 0,467 / 0,681 | 15,4% | 0,249 / 0,645 |
| 2 review | 16,6% | 0,332 / 0,719 | 10,5% | 0,293 / 0,734 |
| 3–9 review | 8,7% | 0,287 / 0,794 | 5,0% | 0,329 / 0,828 |
| từ 10 review | 1,5% | 0,198 / 0,877 | 3,9% | 0,148 / 0,849 |

Ngoài NYC, tỷ lệ bị lọc trải từ 30% (user mới) xuống 1,5% (user lâu năm), chênh hơn nhiều so với NYC. Chỉ cần nhận ra user mới là đã xếp hạng
đúng được nhiều. Trong từng nhóm, AUC có nhóm cao hơn, có nhóm thấp hơn NYC.

**4. Với ngưỡng chốt từ Validation NYC,** M2 gắn cờ 25,1% review, bắt được 57,8% review bị lọc với precision 39,9% (F1 0,472). Trong 500 review
bị nghi nhất, 67,6% đúng là bị lọc. Ngưỡng của NYC vẫn dùng được, nhưng precision cao hơn NYC một phần vì tỷ lệ bị lọc cao hơn.

**5. Mô hình yếu dần theo thời gian ở cả vùng này.** AUC của M2 giảm từ 0,825 (2011) xuống 0,810 (2012), 0,801 (2013) và 0,786 (2014 trở đi).

## Giới hạn

- Hai vùng cùng một nguồn dữ liệu, cùng bộ lọc Yelp, cùng loại nhãn. Kết quả chưa nói được gì về nền tảng khác.
- 12,3% user của vùng này cũng có ở NYC và viết 23,4% số review. Họ rất ít bị lọc (khoảng 2%), nên làm bài toán dễ hơn. Bỏ họ ra, AUC còn 0,771.
- Lịch sử của những user này chỉ tính trong vùng, nên thiếu phần họ viết ở NYC.
- Nhà hàng ở đây thưa review hơn (trung bình 8 review trong 30 ngày, NYC là 25), nên các cột đột biến và quan hệ của P4, P5 có phân bố khác lúc
  train. Kết quả của P4, P5 ở vùng này có thể vì vậy mà bị đánh giá thấp.
- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng review giả.
