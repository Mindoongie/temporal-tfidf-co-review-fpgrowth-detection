# P4: Bất thường và thời gian

Số liệu tính trên YelpNYC, fit/train trên Train (247.270 review, 10,48% bị lọc), chấm trên Validation (54.786 review, 9,58% bị lọc). Phần này không dùng Test.
Tạo lại: `python scripts/make_features.py behavior`, `python scripts/make_features.py anomaly`, rồi `python scripts/analyze_anomaly.py`.
Bảng đầy đủ: `results/anomaly_*.csv`. Biểu đồ: `reports/figures/anomaly_*.png`.

## Câu hỏi

Các đợt tăng review đột ngột theo nhà hàng có chứa nhiều review bị bộ lọc Yelp ẩn không? Phương pháp không nhãn bắt được bao nhiêu so với baseline hành vi P1?

## Phương pháp

- **24 đặc trưng** (không dùng nhãn, không dùng văn bản), chia ba nhóm:
  - **Đột biến và nhịp độ nhà hàng (`tmp_prd_*`, 16 cột):** số review trong ngày/7 ngày/30 ngày, số ngày hoạt động trong tuần, tỷ lệ và điểm z đột biến 7 ngày (nền trượt tối đa 12 tuần liền trước) và 30 ngày (nền trượt tối đa 90 ngày liền trước), cờ đột biến 7 ngày (`cnt >= 3, z >= 2,5, ratio >= 2,0`) và 30 ngày (`cnt >= 5, z >= 2,5, ratio >= 1,8`), đột biến 30 ngày tương đối so với toàn nền tảng Yelp, tỷ trọng review tập trung trong 30 ngày gần nhất, dịch chuyển số sao trung bình và tỷ lệ sao cực đoan (1/5 sao) so với lịch sử trước đó, số ngày từ ngày hoạt động liền trước, tỷ lệ đột ngột trong ngày so với trung bình 30 ngày liền trước.
  - **Tốc độ thời gian của user (`tmp_usr_*`, 4 cột):** số review trong 7 ngày/30 ngày, tỷ trọng review trong 30 ngày gần nhất, tỷ lệ tăng tốc độ 30 ngày so với nền 90 ngày trước.
  - **Điểm bất thường không nhãn (`ano_*`, 4 cột):** điểm percentile trong `[0, 1]` của Isolation Forest trên toàn bộ 20 cột `tmp_*`, Isolation Forest trên 16 cột `tmp_prd_*`, LOF (`novelty=True`, `algorithm="brute"`, lấy mẫu con cố định 10.000 dòng Train và hiệu chuẩn trên 20.000 dòng Train rời) trên 20 cột `tmp_*`, và trung bình IF + LOF.
- **Chống rò rỉ:** toàn bộ thống kê đều chỉ nhìn dữ liệu tới hết Chủ nhật của tuần chứa review (`docs/snapshot.md`), không phá hòa theo `review_id` hay thứ tự dòng (`docs/data.md`). Các bộ dò bất thường, phép điền trung vị và `StandardScaler` chỉ fit trên Train (nén đuôi `sign(x)·log1p(|x|)` trước khi chuẩn hóa). Chưa đủ lịch sử nền thì để NaN.
- **Đánh giá:** AP là metric chính (đoán bừa trên Validation có AP = 0,0958), kèm AUC và khoảng tin cậy 95% bootstrap theo cụm `user_id` (`bootstrap_compare`, 1.000 lần lặp).

## Kết quả

### 1. Các đợt tăng review đột ngột có chứa nhiều review bị lọc hơn không?

**Có, nhưng chỉ rõ rệt ở những đợt đột biến rất mạnh và phần lớn liên quan tới tài khoản mới (1 review) hoặc đột biến tăng sao.**

![Lưu lượng review theo tuần và hai đợt đột biến nổi bật](figures/anomaly_burst_timeline.png)

Tỷ lệ bị bộ lọc Yelp ẩn trong và ngoài đợt đột biến (`results/anomaly_burst_rate.csv`):

| Tập | Tiêu chí | Nhóm | Số review | Tỷ trọng | Bị lọc | Tỷ lệ bị lọc (95%) | Lift |
|---|---|---|---|---|---|---|---|
| Train | Đột biến 7 ngày | Bình thường | 238.899 | 96,6% | 24.923 | 10,43% (10,24–10,62%) | 1,00 |
| Train | Đột biến 7 ngày | Trong đợt đột biến | 8.371 | 3,4% | 986 | 11,78% (11,11–12,49%) | 1,12 |
| Train | Đột biến 30 ngày | Bình thường | 236.048 | 95,5% | 24.626 | 10,43% (10,24–10,63%) | 1,00 |
| Train | Đột biến 30 ngày | Trong đợt đột biến | 11.222 | 4,5% | 1.283 | 11,43% (10,85–12,07%) | 1,09 |
| Train | Bất kỳ (7 hoặc 30 ngày) | Trong đợt đột biến | 17.684 | 7,2% | 1.990 | 11,25% (10,75–11,76%) | 1,07 |
| Validation | Đột biến 7 ngày | Bình thường | 52.808 | 96,4% | 4.987 | 9,44% (9,02–9,90%) | 0,99 |
| Validation | Đột biến 7 ngày | Trong đợt đột biến | 1.978 | 3,6% | 264 | 13,35% (11,82–14,91%) | 1,39 |
| Validation | Đột biến 30 ngày | Bình thường | 52.071 | 95,0% | 4.917 | 9,44% (9,00–9,91%) | 0,99 |
| Validation | Đột biến 30 ngày | Trong đợt đột biến | 2.715 | 5,0% | 334 | 12,30% (11,04–13,61%) | 1,28 |
| Validation | Bất kỳ (7 hoặc 30 ngày) | Trong đợt đột biến | 4.276 | 7,8% | 506 | 11,83% (10,78–12,96%) | 1,23 |

- **Độ nhạy theo cường độ đột biến (`results/anomaly_burst_rate.csv`):** càng tăng ngưỡng `z`, tỷ lệ bị lọc càng cao nhưng độ phủ giảm mạnh. Trên Validation, ở ngưỡng `z_7d >= 4,0` (chỉ 198 review, 0,36%), tỷ lệ bị lọc vọt lên **28,79%** (57/198, CI 22,73–35,35%, **lift 3,00**); trên Train là 13,16% (110/836, lift 1,26). Với `z_30d >= 4,0`, tỷ lệ bị lọc là 15,92% trên Validation (898 review, lift 1,66) và 12,94% trên Train (3.764 review, lift 1,23).
- **Gần một nửa review bị lọc trong con số 28,79% đến từ một nhà hàng (`results/anomaly_burst_thresholds.csv`):** 198 review đó thuộc 20 nhà hàng, riêng `3962` góp 27 trong 57 review bị lọc. Bỏ nhà hàng này ra, tỷ lệ còn **18,40%** (30/163), vẫn cao hơn mức chung 9,58% nhưng cách xa 28,79%. Ở ngưỡng chính (`z_7d >= 2,5`, 233 nhà hàng), bỏ `3962` chỉ làm tỷ lệ giảm từ 13,35% xuống 12,24%, nên kết luận chung không đổi. Khoảng tin cậy ở trên lấy mẫu theo user nên chưa tính tới việc review dồn vào ít nhà hàng.
- **Nhà hàng mới thiếu lịch sử nền cũng có tỷ lệ bị lọc cao:** nhóm thiếu nền cho điểm 7 ngày (review đầu tiên của nhà hàng chưa cách tuần đang xét đủ 14 ngày) có 20,31% bị lọc trên Train (3.727 review) và 13,40% trên Validation (724 review).

![Tỷ lệ bị lọc theo điểm đột biến 30 ngày và theo số review của user](figures/anomaly_burst_filter_rate.png)

- **Kiểm soát số review của user là bước bắt buộc (`results/anomaly_burst_by_user.csv`, Train + Validation):** gần như toàn bộ mức tăng trong đợt đột biến tập trung ở **user chỉ có 1 review** (20,92% so với 18,42%, CI không chồng lấp, lift 1,12). Ở cả ba nhóm user còn lại, chênh lệch trong/ngoài đợt đột biến không rõ rệt:
  - 2 review: 9,29% (8,32–10,22%) so với 9,34% (8,99–9,67%).
  - 3–9 review: 4,49% (3,90–5,04%) so với 4,19% (3,91–4,46%).
  - Từ 10 review: 1,31% (0,87–1,79%) so với 1,58% (1,18–1,99%).
- **Tách theo số sao và chiều dịch chuyển sao (`results/anomaly_burst_by_rating.csv`, Train + Validation):** trong đợt đột biến, review **1 sao** bị lọc 31,90% (so với 26,43%) và **5 sao** bị lọc 13,84% (so với 12,15%), còn review 2–4 sao gần như không đổi (8,20% so với 7,88%). Đợt đột biến đi kèm **tăng sao trung bình nhà hàng > +0,3** có tỷ lệ bị lọc cao hơn rõ (13,67% so với 10,25%), trong khi đợt giảm sao < −0,3 tăng nhẹ (11,65% so với 11,07%).
- **Đợt tăng lớn chưa chắc nhiều review bị lọc (`results/anomaly_burst_episodes.csv`):** hai đợt lớn nhất trên Train là nhà hàng `3237` (188 review trong 6 tuần, 17,6% bị lọc) và `4083` (142 review, chỉ 5,6% bị lọc); nhà hàng `286` (49 review trong 9 tuần) có 0% bị lọc. Ngược lại, trên Validation có những đợt nổi bật như `3962` (57 review, 64,9% bị lọc, `max z_7d = 15,91`, 64,9% user 1 review) và `2440` (47 review, 38,3% bị lọc, 88,7% user 1 review).

### 2. Phương pháp không nhãn bắt được bao nhiêu so với baseline hành vi P1?

**Rất ít — đây là kết quả âm tính rõ ràng.** Trên Validation (đoán bừa AP = 0,0958), mọi phương pháp không nhãn đều thấp hơn xa baseline hành vi P1 (`LightGBM đủ P1`: AP 0,1878, AUC 0,7226).

![So sánh AP giữa phương pháp không nhãn P4, P4 có giám sát, P1 và P1+P4](figures/anomaly_unsupervised_vs_behavior.png)

| Phương pháp | Loại | AP (95%) | AUC (95%) | Chênh AP so với LightGBM đủ P1 |
|---|---|---|---|---|
| Đột biến nhà hàng `z` 7 ngày | Không nhãn | 0,1095 (0,1035–0,1157) | 0,5169 (0,5079–0,5257) | −0,0782 (−0,0871 đến −0,0701) |
| Đột biến nhà hàng `z` 30 ngày | Không nhãn | 0,1084 (0,1026–0,1151) | 0,5194 (0,5110–0,5285) | −0,0794 (−0,0879 đến −0,0710) |
| Đột biến tương đối 30 ngày | Không nhãn | 0,1001 (0,0949–0,1060) | 0,5069 (0,4993–0,5152) | −0,0877 (−0,0960 đến −0,0800) |
| Tỷ trọng nhà hàng 30 ngày | Không nhãn | 0,0944 (0,0900–0,0987) | 0,4786 (0,4702–0,4873) | −0,0934 (−0,1005 đến −0,0865) |
| Số review user trong tuần | Không nhãn | 0,0951 (0,0890–0,1031) | 0,4954 (0,4814–0,5083) | −0,0927 (−0,1015 đến −0,0835) |
| Isolation Forest (`tmp_*`) | Không nhãn | 0,1006 (0,0939–0,1077) | 0,4846 (0,4726–0,4958) | −0,0871 (−0,0964 đến −0,0785) |
| **Isolation Forest (`tmp_prd_*`)** | **Không nhãn** | **0,1186 (0,1123–0,1250)** | **0,5389 (0,5296–0,5476)** | **−0,0691 (−0,0773 đến −0,0616)** |
| LOF (`tmp_*`) | Không nhãn | 0,0998 (0,0932–0,1064) | 0,4849 (0,4734–0,4962) | −0,0880 (−0,0970 đến −0,0794) |
| Kết hợp IF + LOF (`tmp_*`) | Không nhãn | 0,0981 (0,0913–0,1053) | 0,4829 (0,4702–0,4947) | −0,0896 (−0,0990 đến −0,0808) |
| Đối chứng: Isolation Forest (`P1+P4`) | Không nhãn | 0,1044 (0,0967–0,1125) | 0,4950 (0,4817–0,5071) | −0,0834 (−0,0929 đến −0,0742) |
| Đối chứng: LOF (`P1+P4`) | Không nhãn | 0,1187 (0,1110–0,1266) | 0,5447 (0,5339–0,5555) | −0,0691 (−0,0789 đến −0,0606) |
| LR chỉ P4 | Có giám sát | 0,1507 (0,1448–0,1570) | 0,6654 (0,6493–0,6818) | −0,0371 (−0,0435 đến −0,0310) |
| LightGBM chỉ P4 | Có giám sát | 0,1538 (0,1476–0,1604) | 0,6733 (0,6586–0,6880) | −0,0340 (−0,0405 đến −0,0279) |
| LR đủ P1 | Có giám sát | 0,1664 (0,1594–0,1735) | 0,6877 (0,6731–0,7023) | −0,0214 (−0,0259 đến −0,0172) |
| LR P1 + P4 | Có giám sát | 0,1697 (0,1625–0,1769) | 0,6920 (0,6784–0,7062) | −0,0181 (−0,0225 đến −0,0137) |
| LightGBM đủ P1 | Có giám sát | 0,1878 (0,1801–0,1961) | 0,7226 (0,7116–0,7338) | 0,0000 |
| LightGBM P1 + P4 | Có giám sát | 0,1861 (0,1783–0,1942) | 0,7193 (0,7083–0,7308) | −0,0017 (−0,0034 đến +0,0001) |

- **Vì sao khoảng cách giữa không nhãn và P1 lớn đến vậy?** Ngay cả khi cấp đầy đủ toàn bộ đặc trưng `P1+P4` cho Isolation Forest và LOF không nhãn, AP vẫn chỉ đạt 0,1044 và 0,1187 (thấp hơn `LightGBM đủ P1` tới ~0,07–0,08). Điều này cho thấy nút thắt chính nằm ở việc **bộ lọc Yelp ưu tiên nhắm vào tài khoản mới/ít review (là trạng thái phổ biến nhất trên Yelp, không phải "ngoại lệ hiếm")**, còn thuật toán không nhãn chỉ tìm điểm khác biệt/hiếm nói chung trong không gian đặc trưng.
- **Ở nhóm đầu bảng (`results/anomaly_operating_point.csv`):** xếp hạng theo điểm đột biến `z_30d` vẫn có ích hơn hẳn đoán bừa ở Top-500 (`Precision@500 = 0,196` so với nền 0,096; `LOF P1+P4` đạt 0,210), nhưng còn thấp hơn `LightGBM đủ P1` (`0,252`) và `LR P1+P4` (`0,264`).

### 3. P4 có giám sát và khi ghép với P1

- **Khi ghép cả 24 cột P4 vào P1:** `LightGBM P1+P4` đạt AP 0,1861 (giảm nhẹ −0,0017, CI −0,0034 đến +0,0001, chưa có ý nghĩa thống kê); `LR P1+P4` tăng nhẹ lên 0,1697 (so với 0,1664 của `LR đủ P1`).
- **Tách từng nhóm con của P4 (`results/anomaly_models.csv`):**
  - `LightGBM P4 chỉ đột biến nhà hàng`: AP **0,1115**, AUC 0,5405; ghép vào P1 còn giảm nhẹ AP xuống 0,1849 (ΔAP −0,0029, CI −0,0047 đến −0,0011).
  - `LightGBM P4 chỉ tốc độ user`: AP **0,1428**, AUC 0,6626; ghép vào P1 đạt 0,1889 (ΔAP +0,0011, CI 0,0000 đến +0,0024).
  - `LightGBM P4 chỉ điểm bất thường`: AP **0,1315**, AUC 0,6163; ghép vào P1 đạt **0,1903** (ΔAP **+0,0026**, CI +0,0008 đến +0,0042).
- **Độ quan trọng đặc trưng (`results/anomaly_importance.csv`):** trong `LightGBM chỉ P4`, ba cột tốc độ user (`tmp_usr_share_30d`, `tmp_usr_cnt_30d`, `tmp_usr_burst_ratio_30d`) chiếm khoảng **83% tổng gain** (riêng `tmp_usr_share_30d` chiếm 57,9%, `ap_drop = 0,0270`) vì gián tiếp phản ánh user mới/ít hoạt động. Các cột đột biến nhà hàng có đóng góp rất nhỏ (`tmp_prd_extreme_shift_30d`: 0,0035; `tmp_prd_rel_burst_30d`: 0,0032; `tmp_prd_share_30d`: 0,0025; `ano_iforest_burst`: 0,0023).
- **Theo nhóm user (`results/anomaly_segments.csv`):** ở nhóm khó nhất (user 1 review, 22.151 review, tỷ lệ bị lọc 14,7%), `Isolation Forest (tmp_*)` đạt AP 0,1862 (AUC 0,5510), gần tiệm cận `LightGBM đủ P1` (AP 0,1958, AUC 0,5943), nhưng trên user có từ 2 review trở lên thì điểm bất thường không nhãn gần như đoán bừa (AUC 0,52–0,53).
- Các mức tăng nhỏ của `P1 + điểm bất thường` (+0,0026 trên LightGBM) chỉ là tín hiệu thăm dò trên Validation. Khi ghép đủ các nhánh, P4 giúp LR khoảng +0,003 đến +0,004 AP trên cả ba tập. Với LightGBM, mức +0,005 trên Test NYC không lặp lại trên Validation và vùng ngoài NYC, nên không coi là đóng góp (`reports/models.md`, `reports/test.md`, `reports/other_region.md`).

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng "review giả". Một đợt tăng đột biến hợp lệ (khai trương, lên báo, khuyến mãi) cũng tạo điểm đột biến cao dù đa số review được hiển thị (như nhà hàng `4083` hay `286`).
- Dữ liệu chỉ có ngày, không có giờ, nên không phát hiện được các đợt bơm review dồn trong vài phút hay vài giờ.
- Nhãn được thu thập ở đầu năm 2015, còn đặc trưng chỉ nhìn tới hết tuần viết review; các nhà hàng/user mới lúc viết có thể thay đổi trạng thái sau đó. Do suy giảm theo thời gian đã ghi nhận ở P1 (`reports/behavior.md`), kết quả trên Test có thể khác Validation.
- Để chạy ổn định trên 354.363 dòng trong Python, LOF `novelty=True` dùng mẫu con cố định 10.000 dòng Train để tìm láng giềng và hiệu chuẩn trên 20.000 dòng Train rời; Isolation Forest trên `tmp_*` không phân biệt được chiều đột biến dương/âm nên có thể chấm điểm cao cho cả nhà hàng đang *ít review bất thường*.
- Nhóm thiếu lịch sử nền (nhà hàng mới mở) có tỷ lệ bị lọc cao nên cần tách riêng khi diễn giải các điểm đột biến `z`.
