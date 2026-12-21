# Bước 5: Ghép năm nhánh, so sánh M1–M5

Số liệu tính trên YelpNYC, train trên Train (247.270 review), chấm trên Validation (54.786 review, 9,58% bị lọc). Phần này không dùng Test.
Tạo lại: `python scripts/compare_models.py`, rồi `python scripts/compare_models.py --seeds`. Bảng đầy đủ: `results/models_*.csv`.

## Câu hỏi

Ghép năm góc khai phá lại có đoán review bị bộ lọc Yelp ẩn tốt hơn không? Nhánh nào thật sự đóng góp?

**Trả lời ngắn:** có, nhưng gần như toàn bộ phần tăng đến từ văn bản. Hành vi và văn bản (M2) đạt AP 0,240, so với 0,188 khi chỉ
có hành vi. Thêm P3, P4, P5 vào M2 không giúp LightGBM.

## Phương pháp

- Ghép 5 file đặc trưng theo `review_id`, được 185 cột: P1 có 23, P2 có 120, P3 có 11, P4 có 24, P5 có 7.
- Hai mô hình Logistic Regression (LR) và LightGBM, `class_weight=balanced`. Tham số giữ nguyên như bước 4 cho mọi bộ đặc trưng,
  không dò trên Validation, nên chênh lệch AP là do đặc trưng.
- Bốn phép thử, 14 bộ đặc trưng, đã định trước khi xem kết quả: thang cộng dồn M1–M5; bỏ từng nhánh khỏi M5; P1 + từng nhánh;
  P1+P2 + từng nhánh.
- AP là metric chính. Đoán bừa có AP bằng tỷ lệ bị lọc, tức 0,096. Khoảng tin cậy 95% lấy mẫu lại theo user, 1.000 lần. Chênh lệch
  AP tính theo cặp trên cùng các lần lấy mẫu.
- Một nhánh chỉ được coi là tín hiệu chắc khi giúp **cả hai** mô hình.

## Kết quả

**1. Văn bản là nhánh duy nhất làm AP tăng rõ ở cả hai mô hình.**

| Mô hình | Đặc trưng | LR: AP (95%) | LR: chênh so với bậc trước | LightGBM: AP (95%) | LightGBM: chênh so với bậc trước |
|---|---|---|---|---|---|
| M1 | P1 | 0,166 (0,159–0,174) | | 0,188 (0,180–0,196) | |
| **M2** | P1+P2 | 0,232 (0,221–0,243) | **+0,0658** (0,0574 đến 0,0747) | **0,240 (0,229–0,252)** | **+0,0526** (0,0444 đến 0,0610) |
| M3 | P1+P2+P3 | 0,232 (0,221–0,243) | −0,0003 (−0,0009 đến 0,0002) | 0,239 (0,228–0,251) | −0,0014 (−0,0036 đến 0,0007) |
| M4 | P1+P2+P3+P4 | 0,235 (0,224–0,246) | +0,0036 (0,0022 đến 0,0050) | 0,240 (0,229–0,252) | +0,0006 (−0,0017 đến 0,0030) |
| M5 | cả năm | 0,235 (0,224–0,246) | −0,0006 (−0,0009 đến −0,0004) | 0,240 (0,228–0,252) | +0,0001 (−0,0021 đến 0,0028) |

AUC của LightGBM tăng từ 0,723 (M1) lên 0,757 (M2), rồi đứng yên ở 0,756–0,757.

**2. Đổi cách thử, kết luận vẫn vậy.** Bảng dưới là chênh lệch AP khi bỏ một nhánh khỏi M5, và khi thêm một nhánh vào P1 hoặc P1+P2.
Dấu * là khoảng tin cậy không chứa 0.

| Nhánh | Bỏ khỏi M5: LR | Bỏ khỏi M5: LightGBM | Thêm vào P1: LR | Thêm vào P1: LightGBM | Thêm vào P1+P2: LR | Thêm vào P1+P2: LightGBM |
|---|---|---|---|---|---|---|
| P1 | −0,0020 | −0,0066* | | | | |
| **P2** | **−0,0637*** | **−0,0501*** | **+0,0658*** | **+0,0526*** | | |
| P3 | −0,0001 | +0,0005 | +0,0006 | +0,0007 | −0,0003 | −0,0014 |
| P4 | −0,0040* | −0,0000 | +0,0033* | −0,0017 | +0,0034* | −0,0016 |
| P5 | +0,0006* | −0,0001 | −0,0018* | +0,0012 | −0,0009* | −0,0008 |

- **P1:** bỏ hành vi khỏi M5 chỉ làm AP giảm ít, dù P1 là baseline. P3 và P4 cũng có cột đo mức hoạt động của user, nên thay được
  phần lớn P1. Điều này không có nghĩa hành vi vô ích.
- **P3:** không giúp mô hình nào, ở cả ba phép thử.
- **P4:** giúp LR một chút (khoảng +0,003 đến +0,004 AP, ổn định ở cả ba phép thử) nhưng không giúp LightGBM, nên chưa phải tín hiệu
  chắc. Một cách giải thích, chưa kiểm chứng: cột tốc độ của P4 là dạng kết hợp các cột P1 mà LightGBM tự học được, còn LR thì không.
- **P5:** không giúp LightGBM, và làm LR kém đi rất nhẹ.

**3. Độ quan trọng cao không có nghĩa là có thông tin mới.** Trong M5, P4 chiếm 17% gain của LightGBM (P1 53%, P2 29%, P3 và P5 mỗi
nhánh khoảng 0,5%). Nhưng bỏ P4 thì AP không đổi, vì các nhánh còn lại đã có thông tin đó. Nên đánh giá nhánh bằng phép bỏ ra,
không bằng gain.

**4. Văn bản giúp nhiều nhất ở chỗ hành vi bí nhất: user mới.** AP của LightGBM theo số review user đã viết tới lúc đó:

| User có | Review | Tỷ lệ bị lọc | M1: AP / AUC | M2: AP / AUC | M5: AP / AUC |
|---|---|---|---|---|---|
| 1 review | 22.151 | 14,7% | 0,196 / 0,594 | 0,250 / 0,658 | 0,252 / 0,658 |
| 2 review | 8.788 | 9,0% | 0,178 / 0,693 | 0,272 / 0,744 | 0,267 / 0,744 |
| 3–9 review | 15.062 | 5,5% | 0,236 / 0,791 | 0,248 / 0,824 | 0,250 / 0,825 |
| từ 10 review | 8.785 | 4,4% | 0,529 / 0,922 | 0,513 / 0,957 | 0,513 / 0,953 |

Nhóm cuối chỉ có 63 tài khoản có review bị lọc nên AP dao động mạnh, không nên so các mô hình trên nhóm này.

**5. Dùng để lọc review thì vẫn còn yếu.**

| LightGBM | Precision@500 | Precision@1000 | Precision@5000 | F1 tốt nhất | Precision / Recall ở ngưỡng đó |
|---|---|---|---|---|---|
| M1 | 0,252 | 0,230 | 0,230 | 0,270 | 0,181 / 0,531 |
| M2 | 0,452 | 0,380 | 0,276 | 0,305 | 0,224 / 0,475 |
| M5 | 0,434 | 0,374 | 0,273 | 0,305 | 0,213 / 0,536 |

Trong 500 review bị M2 nghi nhất, 45% đúng là bị lọc, gấp gần 5 lần tỷ lệ chung. Ngưỡng F1 được chọn trên chính Validation nên số F1
hơi lạc quan. Gắn cờ mọi review cũng đã có F1 0,175.

**6. Chênh lệch giữa M2 và M5 nhỏ ngang dao động ngẫu nhiên khi train.**

Train lại LightGBM với 4 seed, giữ nguyên mọi thứ khác. Không mô hình nào trong M3–M5 hơn M2 một cách ổn định:

| Seed | M2 | M3 | M4 | M5 |
|---|---|---|---|---|
| 42 (bảng chính) | 0,2404 | 0,2390 | 0,2396 | 0,2397 |
| 1 | 0,2405 | 0,2391 | 0,2398 | 0,2391 |
| 2 | 0,2391 | 0,2396 | 0,2390 | 0,2390 |
| 3 | 0,2395 | 0,2363 | 0,2372 | 0,2397 |

Phần tăng của văn bản (+0,05) lớn hơn dao động này hơn mười lần.

## Mô hình chốt cho bước 6

**LightGBM M2 (P1+P2)** là mô hình chính: AP ngang M5 mà chỉ cần 143 cột thay vì 185. Bước 6 vẫn báo cáo đủ M1–M5, kể cả các nhánh không
giúp, và dùng ngưỡng F1 trong `results/models_operating_point.csv`. Kết quả: [Test NYC](test.md), [vùng ngoài NYC](other_region.md).

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng review giả. Mô hình học cách bộ lọc quyết định.
- "Không giúp mô hình" không có nghĩa nhánh đó vô ích: luật của P3, các đợt đột biến của P4 và phần tìm nhóm giả lập của P5 là kết quả
  riêng ở bước 4.
- Đặc trưng nhóm user của P3 chỉ phủ 0,75% review, nên khó thay đổi AP của cả tập dù có tín hiệu.
- Chỉ thử một bộ tham số. Kết luận có thể khác nếu tinh chỉnh riêng cho từng bộ đặc trưng.
- Có 26 phép so chênh lệch khác nhau, chưa hiệu chỉnh cho so sánh nhiều lần. Các chênh lệch rất nhỏ, dù khoảng không chứa 0, nên đọc thận trọng.
- Mô hình yếu dần theo thời gian ([behavior.md](behavior.md)): AUC của M1 giảm từ 0,723 xuống 0,699 trên Test, M2 chỉ từ 0,757 xuống 0,752.
