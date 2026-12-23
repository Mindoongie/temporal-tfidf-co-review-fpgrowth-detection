# Slide Thuyết trình: Khai phá bài đánh giá bị bộ lọc Yelp ẩn

> **Nguồn:** [overleaf_report.pdf](overleaf_report.pdf) · **Hình ảnh:** [reports/figures/](reports/figures/) · **Số liệu:** [results/](results/)

---

## Slide 1: Trang bìa

![Logo UET - Viện Trí tuệ Nhân tạo](reports/figures/uet_ai_logo.png)

# Khai phá bài đánh giá bị bộ lọc Yelp ẩn trên dữ liệu YelpNYC và YelpZip

*Phân tích từ năm góc khai phá: Hành vi, Văn bản, Luật kết hợp và tập phổ biến, Bất thường theo thời gian và Quan hệ người dùng – nhà hàng*

- **Đơn vị:** ĐHQGHN — Trường ĐH Công nghệ — Viện Trí tuệ Nhân tạo
- **Học phần:** Khai phá dữ liệu · Hà Nội, 12/2026
- **Nhóm thực hiện:** Nguyễn Thị Lan Anh (24022256) · Lê Hoàng Thảo Anh · Lê Hồng Phương Chi · Nguyễn Thị Thu Cúc · Nguyễn Thị Hiền · Vũ Hoàng Diệu Linh

---

## Slide 2: Đặt vấn đề & Bản chất nhãn

- **2 câu hỏi nghiên cứu:**
  1. Bài bị bộ lọc Yelp ẩn khác bài hiển thị ở điểm nào (nhìn từ 5 góc khai phá)?
  2. Ghép 5 góc lại có dự đoán tốt hơn mô hình nền hành vi không? *(báo cáo cả kết quả âm tính)*
- **Ý nghĩa đúng của nhãn:**
  - `label = 1`: bị bộ lọc tự động ẩn vào *not recommended* (không phải bằng chứng gian lận).
  - Luôn gọi là **bài đánh giá bị bộ lọc Yelp ẩn**, không gọi là *review giả*.
- **Đặc thù bài toán:** Bộ lọc nghiêng mạnh về tài khoản mới (user 1 bài ~23% vs ≥10 bài ~1,6%); dữ liệu gốc chỉ có 6 trường (**chỉ có ngày, không có giờ**).

---

## Slide 3: Dữ liệu YelpNYC & YelpZip

- **Nguồn:** Science Data Bank (bản phân phối lại của Rayana & Akoglu, KDD 2015); ghép thành công **914/923** nhà hàng NYC.

| Tập dữ liệu | Vai trò | Số bài | Số user | Nhà hàng | Bị lọc |
|---|---|---:|---:|---:|---:|
| `yelpnyc` | Tập chính | 354.363 | 158.982 | 914 | 10,27% |
| `yelpzip_other` | Mở rộng ngoài NYC | 254.095 | 115.502 | 4.130 | 17,34% |
| `yelpnyc_dev` | Phát triển nhanh | 34.841 | 26.652 | 80 | — |

- **Sạch ở cấp bản ghi:** 0% giá trị thiếu, 0 văn bản rỗng, 1.359 dòng trùng text hoàn toàn.
- **Lệch độ dày hai phía:** **81,80%** user có `< 3` bài (bậc trung vị = 1) vs nhà hàng trung vị **218 bài** (max 7.378) ⇒ tìm nhóm user phủ thấp, góc nhìn nhà hàng dày dữ liệu hơn.

---

## Slide 4: Quy trình 6 bước & Chia tập theo thời gian

![Kiến trúc quy trình sáu bước](reports/figures/pipeline_6_steps.png)

- **Train:** 247.270 bài (69,8%, → 29/12/2013) · **Val:** 54.786 bài (15,5%, → 20/07/2014) · **Test NYC:** 52.307 bài (14,8%, → 07/01/2015).
- Cắt đúng ranh giới **Chủ nhật**; 5 nhánh tạo **185 đặc trưng** không dùng nhãn.

---

## Slide 5: Chống rò rỉ dữ liệu & Giao thức đánh giá

- **2 bẫy rò rỉ trong tệp gốc:**
  - Trong từng nhà hàng, bài bị lọc luôn xếp trước bài hiển thị ⇒ cấm phá hòa theo `review_id` / thứ tự dòng.
  - Thứ tự `user_id` tự đạt AUC ≈ 0,71 ⇒ cấm sắp/cắt theo `user_id`.
- **3 bất biến tự động (167 kiểm thử):** Bất biến tương lai (chốt theo cuối tuần Chủ nhật) · Bất biến nhãn · Bất biến thứ tự dòng.
- **Đánh giá chuẩn hóa:**
  - **AP** là metric chính (nền ngẫu nhiên: 0,0958 Val | 0,0999 Test | 0,1734 Ngoài NYC), kèm **AUC** và **F1** ở ngưỡng khóa trên Val.
  - **Bootstrap theo cụm `user_id`** (1.000 lần) vì 98,9% user ≥2 bài cùng nhãn.
  - 2 mô hình mặc định (`class_weight=balanced`): **Logistic Regression** & **LightGBM** (200 cây).

---

## Slide 6: P1 — Hành vi người dùng & số sao

![Tổng quan nhánh P1 hành vi](reports/figures/behavior_overview.png)

- **23 đặc trưng** (3 số sao + 13 user + 7 nhà hàng); trung bình sao luôn loại chính bài đang xét.
- **Kết quả Validation NYC:** LightGBM đạt **AP 0,1878 · AUC 0,7226** (LR: 0,1664; luật đơn giản: 0,1364).
- **3 phát hiện chính:**
  - Độ mới tài khoản mạnh nhất; user 1 bài chấm 1 sao bị lọc **39,40%**.
  - Bộ lọc phán theo tài khoản: **98,9%** user ≥2 bài đồng nhất nhãn.
  - **Điểm mù:** user 1 bài chiếm 62% bài bị lọc nhưng AUC chỉ **0,5943**; mô hình suy giảm theo thời gian (**0,786 → 0,670**).

---

## Slide 7: P2 — Văn bản: Phong cách & Bài gần trùng

![Trùng lặp nội dung và đóng góp nhóm đặc trưng P2](reports/figures/text_duplicates_and_models.png)

- **120 đặc trưng:** 16 phong cách + 4 gần trùng (**MinHash/LSH** trên cụm 3 từ, Jaccard ≥ 0,5) + 100 nội dung (**TF-IDF 20k + SVD**).
- **Khác biệt phong cách:** bài bị ẩn ngắn hơn (**86,5 vs 128,6 từ**), nhiều chấm than hơn chút ít (0,243 vs 0,160/câu); chữ hoa & ngôi xưng không phân biệt.
- **Từ ngữ:** bị lọc nói chung chung/gay gắt (*food, staff, rude, worst*); hiển thị chi tiết món ăn (*pork, brunch, sauce, dumplings*).
- **Bài gần trùng (hiếm: 0,37% Val):** bài **>50 từ** trùng user khác bị lọc **71,69%** (gấp 9× bài thường 7,93%).

---

## Slide 8: P2 — Văn bản bù đúng điểm mù của Hành vi

| Bộ đặc trưng | LR AP | LightGBM AP (95% CI) | AUC | ΔAP so với P1 |
|---|---:|---|---:|---|
| P1 (23 cột) | 0,1664 | 0,1878 (0,1801–0,1961) | 0,7226 | — |
| P2 (120 cột) | 0,2166 | 0,2210 (0,2085–0,2344) | 0,7122 | +0,0333* |
| **P1 + P2 (143 cột)** | **0,2321** | **0,2404 (0,2288–0,2523)** | **0,7566** | **+0,0526\*** |

- **Cả 3 nhóm văn bản đều giúp P1:** SVD (**+0,0296**) · Phong cách (**+0,0281**) · Gần trùng (**+0,0264**, riêng cờ quá ngắn +0,0096).
- **Đột phá ở user 1 bài:** AP **0,1958 → 0,2501**, AUC **0,5943 → 0,6582**.
- **Lỗi chính (top 5.251 bài):** bắt đúng 1.424 (85% user mới), báo nhầm 3.827 (93% user mới viết ngắn ~71 từ), bỏ sót nặng 885 bài (tài khoản cũ TB 243 ngày).

---

## Slide 9: P3 — Luật kết hợp & Nhóm đồng đánh giá

![Xu hướng luật P3 và tỷ lệ bị lọc trong nhóm đồng đánh giá](reports/figures/patterns_rules_and_groups.png)

- **11 đặc trưng không nhãn:** 1.646 tập phổ biến (**FP-Growth** ≥ 5%) + nhóm đồng review (**LCM**, cửa sổ 28 ngày, ≥ 3 lần chung).
- **Luật kết hợp (443 luật, chỉ phân tích):** *1 sao + user 1 bài + NH ≤ 50* đạt **47,51%** (Train) / **30,28%** (Val, Lift 3,16). Luật 1 sao yếu dần qua năm (**38,1% → 16,7%**), riêng mẫu *ngày đầu + ≤25 từ + NH >1.000* giữ ổn định **~31%**.
- **Nhóm đồng đánh giá:** 932 nhóm, độ phủ cuối tuần thấp (**0,76%**); so đúng user cùng mức hoạt động bị lọc **gấp ~3×** (**5,87% vs 2,12%**).
- **Kết quả âm tính với mô hình:** P1 + P3 chỉ đạt AP **0,1885** (+0,0007, CI chứa 0).

---

## Slide 10: P4 — Đột biến lưu lượng theo thời gian

![Lưu lượng review theo tuần và hai đợt đột biến nổi bật](reports/figures/anomaly_burst_timeline.png)

![Tỷ lệ bị lọc theo điểm đột biến 30 ngày và theo số bài của user](reports/figures/anomaly_burst_filter_rate.png)

- **Trên Val:** đột biến 7 ngày bị lọc **13,35% vs 9,44%** (Lift 1,39); siết `z ≥ 4,0` lên **28,79%** (nhưng 27/57 bài từ 1 nhà hàng, bỏ ra còn 18,40%).
- **Kiểm soát user:** chênh lệch tập trung ở **user 1 bài** (**20,92% vs 18,42%**); nhóm ≥2 bài không khác biệt.

---

## Slide 11: P4 — Bất thường không nhãn vs Mô hình nền P1

![So sánh AP giữa phương pháp không nhãn P4, có giám sát và P1](reports/figures/anomaly_unsupervised_vs_behavior.png)

- **24 đặc trưng:** 16 đột biến nhà hàng + 4 tốc độ user + 4 điểm **Isolation Forest / LOF** (không nhãn).
- **Kết quả âm tính rõ ràng:** IF tốt nhất chỉ đạt **AP 0,1186** (AUC 0,5389); cấp đủ `P1+P4` cho LOF vẫn chỉ **0,1187** — thua xa LightGBM P1 (**0,1878**).
- **Lý do:** thuật toán không nhãn tìm điểm *hiếm/ngoại lệ*, còn bộ lọc Yelp nhắm mạnh vào **user mới (81,8% nền tảng)**. Ghép P4 vào P1 không cải thiện LightGBM (0,1861).

---

## Slide 12: P5 — Đồ thị nhà hàng: Khôi phục & Xếp hạng nhóm

![Hiệu năng tìm lại nhóm giả lập và xếp hạng cụm P5](reports/figures/graph_recovery_and_ranking.png)

- **Khôi phục nhóm giả lập (8 seed mới, Jaccard 0,80):** tách chiều sao + lọc mật độ tìm lại **59/64 nhóm** (**92,2% Recall**, **38,8% Precision**, **4/16 báo nhầm**) — vượt xa P3 chính thức (**3/64**, 0,17% Prec, 11/16 báo nhầm).
- **Xếp hạng bằng đồ thị ngẫu nhiên (20 seed):** điểm kết hợp `≥ 20` nâng Precision **36,8% → 81,4%**, F1 **51,7% → 80,4%**, Recall **79,4%**, báo nhầm thường **3/40**.
- **Giới hạn:** đối chứng hợp lệ cùng chấm 5 sao vẫn báo nhầm **35/40**. Trên Val gốc tìm thấy 9 cụm (46 bài, cao nhất 19,93) ⇒ dùng để **ưu tiên xem xét**.

---

## Slide 13: Bước 5 — Hợp nhất 185 đặc trưng & Chọn M1–M5

![Thang cộng dồn M1-M5 và phép thử bỏ/thêm từng nhánh](reports/figures/models_m1_m5_ablation.png)

- **185 cột (P1=23, P2=120, P3=11, P4=24, P5=7)** trên Validation NYC (nền 0,0958):
  - **Chỉ P2** cải thiện chắc chắn ở cả LR (**+0,0658\***) lẫn LightGBM (**+0,0526\***).
  - **Gain ≠ thông tin mới:** P4 chiếm 17% gain của M5 nhưng bỏ P4 khỏi M5 thì AP không đổi (**0,0000**).
  - Dao động 4 seed của M2 (0,2391–0,2405) lớn hơn chênh lệch giữa M2 và M5.
- **Chốt mô hình:** **LightGBM M2 (P1+P2, 143 đặc trưng)** — AP **0,2404**, AUC **0,7566**, Prec@500 **0,4520**, ngưỡng F1 khóa **0,6907**.

---

## Slide 14: Bước 6 — Test NYC & Kiểm tra ngoài NYC

![So sánh AP M1-M5 trên 3 tập và AUC M2 theo phân khúc user](reports/figures/test_and_other_region.png)

- **Test NYC (52.307 bài, lọc 9,99% — chấm 1 lần):**
  - LightGBM M2: **AP = 0,2511** (2,51× nền) · **AUC = 0,7524** · **P2 = +0,0693\***.
  - M1 tụt AUC do drift (0,7226 → 0,6990), M2 giữ vững (0,7566 → 0,7524).
  - Ngưỡng 0,6907: Recall **50,11%**, Precision **22,89%**, F1 **0,3142**, **Prec@500 = 0,4647**.
- **Ngoài NYC (254.095 bài, lọc 17,34%):**
  - LightGBM M2: **AP = 0,4277** (2,47× nền) · **AUC = 0,8035** *(cao hơn do tỷ lệ lọc nền cao & chênh lệch user mới/cũ dốc hơn: 30,4% → 1,5%)*.
  - P2 vẫn là nhánh duy nhất giúp rõ (**+0,0429\***); P3, P4, P5 không giúp LightGBM.

---

## Slide 15: Kết luận, Giới hạn & Hướng phát triển

| Nhánh | Phát hiện chính | Giúp mô hình tổng hợp? |
|---|---|---|
| **P1** Hành vi | Độ mới tài khoản mạnh nhất; 98,9% user ≥2 bài cùng nhãn | Mô hình nền (M1) |
| **P2** Văn bản | Ngắn hơn (86,5 vs 128,6 từ); trùng >50 từ lọc 71,7% | **Có** (+0,043 đến +0,069 AP) |
| **P3** Luật/Tập PB | *1 sao + mới + NH ≤50* lọc 47,5%; nhóm lọc gấp ~3× | Không (phủ thấp, trùng P1) |
| **P4** Thời gian | Đột biến mạnh dồn ở user 1 bài; IF/LOF ≤ 0,119 AP | Chỉ giúp LR nhẹ (+0,003–0,004) |
| **P5** Đồ thị | Tìm lại 59/64 nhóm (P3: 3/64); F1 xếp hạng 80,4% | Không giúp cấp từng bài |

- **Kết luận:** Mô hình tốt nhất (**Precision 22,9% @ Recall 50,1%**) **chưa đủ để thay thế bộ lọc Yelp**.
- **Giới hạn:** Nhãn chụp đầu 2015 lệch mốc tuần · thiếu giờ phút · 81,8% user `<3` bài · suy giảm theo thời gian.
- **Hướng tới:** Huấn luyện lại theo cửa sổ trượt · biểu diễn văn bản diễn giải tốt hơn SVD · kiểm chứng P5 trên đợt tăng hợp lệ dài ngày.
