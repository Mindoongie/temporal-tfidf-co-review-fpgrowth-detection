# Bước 6: Kết quả trên Test NYC

Test gồm 52.307 review mới nhất (sau 20/07/2014 đến 07/01/2015), 9,99% bị lọc. Mỗi mô hình chỉ chấm một lần.
Script: `python scripts/evaluate_test.py` (đã chạy, chạy lại sẽ bị từ chối). `--reuse` lập lại bảng từ điểm đã lưu.
Bảng đầy đủ: `results/test_*.csv`. Vùng ngoài NYC: [other_region.md](other_region.md).

**Trả lời ngắn:** hành vi + văn bản (LightGBM M2) đạt **AP 0,251**, gấp 2,5 lần đoán bừa, và giữ được mức của Validation. Văn bản là
phần đóng góp lớn nhất. Mô hình không đủ tốt để thay bộ lọc.

## Chốt trước khi mở nhãn Test

- Train chỉ trên Train, tham số và đặc trưng như bước 5. Script kiểm tra điểm Validation trùng bước 5 rồi mới đọc nhãn Test.
- Mô hình chính là **LightGBM M2 (P1+P2)**. Báo cáo đủ M1–M5 với cả hai thuật toán.
- Ngưỡng F1 lấy từ Validation, không dò lại trên Test.
- Khoảng tin cậy 95% lấy mẫu lại theo user, 1.000 lần.

## Kết quả

**1. Kết quả giữ được trên dữ liệu mới, và văn bản vẫn giúp nhiều nhất.** Đoán bừa có AP 0,100 trên Test và 0,096 trên Validation.

| Mô hình | LR: AP Test (95%) | LR: AP Val | LightGBM: AP Test (95%) | LightGBM: AP Val | LightGBM: AUC Test (Val) |
|---|---|---|---|---|---|
| M1: P1 | 0,175 (0,167–0,183) | 0,166 | 0,182 (0,175–0,190) | 0,188 | 0,699 (0,723) |
| **M2: + P2** | 0,236 (0,225–0,248) | 0,232 | **0,251 (0,239–0,266)** | 0,240 | **0,752** (0,757) |
| M3: + P3 | 0,237 (0,226–0,249) | 0,232 | 0,252 (0,239–0,266) | 0,239 | 0,752 (0,757) |
| M4: + P4 | 0,240 (0,229–0,253) | 0,235 | 0,257 (0,244–0,272) | 0,240 | 0,751 (0,757) |
| M5: + P5 | 0,240 (0,228–0,253) | 0,235 | 0,256 (0,243–0,270) | 0,240 | 0,753 (0,756) |

AP của M2 trên Test cao hơn Validation chủ yếu vì tỷ lệ bị lọc cao hơn: ở cả hai tập, AP đều gấp khoảng 2,5 lần đoán bừa, còn AUC
giảm nhẹ. Hành vi một mình (LightGBM M1) thì yếu đi theo thời gian, đúng như P1 đã dự báo.

**2. Mức tăng AP khi thêm từng nhánh (so với bậc trước).** Dấu * là khoảng tin cậy không chứa 0.

| Thêm | LR: Test | LR: Val | LightGBM: Test | LightGBM: Val |
|---|---|---|---|---|
| **P2** | **+0,0612*** | +0,0658* | **+0,0693*** (0,0594 đến 0,0811) | +0,0526* |
| P3 | +0,0011* | −0,0003 | +0,0005 | −0,0014 |
| P4 | +0,0031* | +0,0036* | +0,0050* (0,0021 đến 0,0078) | +0,0006 |
| P5 | −0,0002 | −0,0006* | −0,0010 | +0,0001 |

- **P2:** tín hiệu chắc, đúng ở cả hai mô hình và cả hai tập.
- **P4:** trên Test giúp cả hai mô hình một chút. Với LightGBM, mức này không xuất hiện trên Validation, và chỉ nhỉnh hơn dao động do
  seed đo ở bước 5 (tới khoảng 0,003). Kiểm tra thêm ở vùng ngoài NYC
  thì mức tăng này không lặp lại ([other_region.md](other_region.md)), nên không coi là đóng góp cho LightGBM.
- **P3, P5:** không có đóng góp đáng kể.
- M4 có AP cao nhất trên Test, nhưng mô hình chính **vẫn là M2** như đã chốt. Đổi sang M4 sau khi nhìn Test là chọn mô hình bằng Test.

**3. Với ngưỡng chốt từ Validation, M2 bắt được một nửa số review bị lọc.**

| LightGBM | Gắn cờ | Precision | Recall | F1 | Precision@500 | Precision@1000 | Precision@5000 |
|---|---|---|---|---|---|---|---|
| M1 | 29,7% | 0,178 | 0,530 | 0,267 | 0,256 | 0,240 | 0,212 |
| **M2** | 21,9% | **0,229** | **0,501** | **0,314** | 0,465 | 0,400 | 0,278 |
| M4 | 22,4% | 0,228 | 0,509 | 0,314 | 0,494 | 0,408 | 0,284 |
| M5 | 25,9% | 0,220 | 0,570 | 0,317 | 0,462 | 0,396 | 0,285 |

Trong các review M2 gắn cờ, khoảng 77% thực ra được Yelp hiển thị. Riêng 500 review nghi nhất thì 46% đúng là bị lọc.

**4. Theo số review user đã viết (LightGBM, AP / AUC).**

| User có | Review | Tỷ lệ bị lọc | M1: Test | M2: Test | M2: Validation |
|---|---|---|---|---|---|
| 1 review | 21.702 | 15,4% | 0,195 / 0,572 | 0,249 / 0,645 | 0,250 / 0,658 |
| 2 review | 8.326 | 10,5% | 0,186 / 0,676 | 0,293 / 0,734 | 0,272 / 0,744 |
| 3–9 review | 13.755 | 5,0% | 0,150 / 0,773 | 0,329 / 0,828 | 0,248 / 0,824 |
| từ 10 review | 8.524 | 3,9% | 0,059 / 0,696 | 0,148 / 0,849 | 0,513 / 0,957 |

**Ở user từ 10 review, kết quả không giữ được.** AP của M1 giảm từ 0,529 xuống 0,059, của M2 từ 0,513 xuống 0,148. Nhóm này rất ít
tài khoản có review bị lọc (63 trên Validation, 52 trên Test), nên con số cao ở Validation chủ yếu dựa vào vài chục tài khoản có hành
vi dễ nhận ra. Vì sao kiểu hành vi đó không lặp lại thì chưa kiểm chứng.

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng review giả.
- Chỉ một lần chia theo thời gian và một thành phố. Vùng ngoài NYC xem [other_region.md](other_region.md).
- Khoảng tin cậy chỉ tính sai số do lấy mẫu review Test, chưa tính dao động do seed khi train.
- Chưa hiệu chỉnh cho so sánh nhiều lần, nên các chênh lệch cỡ vài phần nghìn cần đọc thận trọng.
- Mô hình train tới hết 2013. Train thêm cả Validation có thể tốt hơn, nhưng khi đó ngưỡng chọn trên Validation không còn hợp lệ.
