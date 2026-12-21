# P1: Hành vi

Số liệu tính trên YelpNYC, train trên Train, chấm trên Validation (54.786 review, 9,58% bị lọc). Phần này không dùng Test.
Tạo lại: `python scripts/make_features.py behavior` rồi `python scripts/analyze_behavior.py`. Bảng đầy đủ: `results/behavior_*.csv`.

## Câu hỏi

Chỉ với hành vi và số sao, đoán được bộ lọc Yelp tới đâu? Đặc trưng nào quan trọng nhất?

## Phương pháp

- **23 đặc trưng**, không dùng nhãn và không dùng văn bản: số sao của review (`raw_`, 3 cột), lịch sử user (`beh_`, 13 cột),
  lịch sử nhà hàng (`prd_`, 7 cột). Mỗi review chỉ nhìn dữ liệu tới hết tuần của nó.
- Số sao trung bình của user và nhà hàng **loại chính review đang xét**. Chưa có lịch sử thì để trống (NaN).
- Hai mô hình, tham số mặc định, không dò trên Validation: Logistic Regression và LightGBM, `class_weight=balanced`.
- AP là metric chính. Đoán bừa có AP bằng tỷ lệ bị lọc, tức 0,096. Khoảng tin cậy 95% lấy mẫu lại **theo user**, vì các review
  của cùng một user gần như luôn có cùng nhãn.

## Kết quả

**1. Hành vi đoán được gấp đôi mức đoán bừa, nhưng còn xa mới tái tạo được bộ lọc.**

| Mô hình | AP (95%) | AUC |
|---|---|---|
| Luật đơn giản: user càng ít review càng đáng ngờ | 0,136 (0,132–0,141) | 0,642 |
| Logistic Regression, đủ P1 | 0,166 (0,159–0,174) | 0,688 |
| **LightGBM, đủ P1** | **0,188 (0,180–0,196)** | **0,723** |

Ở ngưỡng có F1 tốt nhất trên Validation, LightGBM bắt được 53% số review bị lọc với độ chính xác 18% (F1 0,27).

**2. Độ mới của tài khoản là tín hiệu mạnh nhất.** Xáo cột "số ngày từ review đầu tiên của user" làm AP giảm nhiều nhất (0,023).
Trên Train, tỷ lệ bị lọc giảm mạnh khi user có nhiều review hơn, và review 1 sao bị lọc nhiều nhất trong hầu hết các nhóm:

| User có | 1 sao | 2 sao | 3 sao | 4 sao | 5 sao |
|---|---|---|---|---|---|
| 1 review | 39,4% | 23,6% | 15,6% | 15,7% | 19,8% |
| 2 review | 17,3% | 10,6% | 8,3% | 8,2% | 10,2% |
| 3–9 review | 7,0% | 4,0% | 3,3% | 3,3% | 4,9% |
| từ 10 review | 2,0% | 0,5% | 0,6% | 0,9% | 1,0% |

**3. Cả ba nhóm đặc trưng không quan trọng như nhau.** Bỏ nhóm user, AP giảm 0,043. Bỏ nhóm nhà hàng, giảm 0,022. Bỏ ba cột số
sao, AP không đổi (chênh −0,0002, khoảng −0,0014 đến 0,0012), vì cột "lệch so với nhà hàng" đã chứa thông tin số sao.

**4. Bộ lọc gần như phán theo tài khoản.** Trong 45.921 user có từ 2 review trở lên (Train và Validation), 91,2% có mọi review
được hiển thị, 7,7% có mọi review bị lọc, chỉ 1,1% lẫn lộn.

**5. Chỗ khó nhất là user mới có 1 review.** Nhóm này chiếm 62% số review bị lọc, nhưng hành vi gần như không phân biệt được ai
với ai (AUC 0,594).

| User có | Review | Tỷ lệ bị lọc | AP (95%) | AUC |
|---|---|---|---|---|
| 1 review | 22.151 | 14,7% | 0,196 (0,187–0,207) | 0,594 |
| 2 review | 8.788 | 9,0% | 0,178 (0,157–0,206) | 0,693 |
| 3–9 review | 15.062 | 5,5% | 0,236 (0,189–0,292) | 0,791 |
| từ 10 review | 8.785 | 4,4% | 0,529 (0,382–0,669) | 0,922 |

AP cao của nhóm cuối chỉ dựa trên 63 tài khoản có review bị lọc, nên khoảng tin cậy rất rộng.

**6. Mô hình yếu dần theo thời gian.** Train trên dữ liệu trước 2012 rồi chấm từng quý: AUC giảm từ 0,786 (quý 1/2012) xuống 0,670
(quý 3/2014). Train thêm dữ liệu mới giúp được một phần: ở quý 1/2014, AUC tăng từ 0,682 lên 0,732 khi train tới hết 2013.

## Giới hạn

- Nhãn là quyết định của bộ lọc Yelp, không phải bằng chứng review giả.
- Nhãn phản ánh trạng thái lúc dữ liệu được thu thập (đầu 2015), còn đặc trưng chỉ nhìn tới tuần viết review. User mới lúc viết
  nhưng sau đó hoạt động đều có thể đã được hiển thị lại. Đây có thể là một lý do mô hình yếu dần, nhưng chưa kiểm chứng được.
- Vì mục 6, báo cáo này dự đoán hành vi sẽ yếu hơn trên Test. Bước 6 cho thấy đúng như vậy: AUC của LightGBM giảm từ 0,723 xuống 0,699,
  AP từ 0,188 xuống 0,182 ([test.md](test.md)).
- Các cột đo lịch sử user có liên quan chặt với nhau, nên xáo từng cột đánh giá thấp vai trò của mỗi cột. Nên đọc theo nhóm.
