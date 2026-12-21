# Xếp hạng nhóm đồng đánh giá trên YelpNYC

**Nên dùng điểm kết hợp để xếp thứ tự xem xét và giữ lại toàn bộ cảnh báo.**
Trong kịch bản thông thường, ngưỡng 20 nâng precision từ 36,8% lên 81,4%
nhưng bỏ sót thêm 12 nhóm bơm. Khi áp ngưỡng này trên Validation gốc,
không nhóm nào trong 9 nhóm ứng viên vượt ngưỡng.

## Câu hỏi

Có thể giảm số nhóm cần xem xét và tăng precision mà vẫn tìm lại ít nhất
80% nhóm bơm không? Mục tiêu thử nghiệm là precision từ 65%, recall từ
80% và F1 nhóm từ 70% trong kịch bản thông thường.

## Thiết kế

Giữ [P5 theo sao và lọc mật độ](restaurant_group_recovery.md) làm mốc.
Cả năm cách nhận cùng tập ứng viên trong cửa sổ 30 ngày kết thúc vào Chủ nhật.

- **Giữ toàn bộ** không lọc ứng viên nào, dùng làm mốc so sánh.
- **Quay lại** giữ nhóm có ít nhất hai thành viên hoạt động ở cả tuần hiện tại
  và phần trước của cửa sổ.
- **Cosine** hiệu chỉnh số người chung theo độ phổ biến của hai nhà hàng.
- **Đồ thị ngẫu nhiên** so số cạnh trong cụm với kỳ vọng khi ghép ngẫu nhiên
  các đầu cạnh và giữ nguyên bậc người dùng lẫn nhà hàng.
- **Kết hợp** điều chỉnh điểm đồ thị ngẫu nhiên theo mức tập trung của
  thành viên, mức đồng thuận về sao và tỷ lệ thành viên quay lại.

[Công thức và lệnh tái lập](../docs/restaurant_graph_features.md#xếp-hạng-nhóm-bằng-đồ-thị-ngẫu-nhiên)
dùng dữ liệu đã quan sát tới cuối tuần. Mã review chỉ dùng để nối bằng chứng.
Các điểm xếp hạng không dùng nhãn Yelp hay thông tin về nhóm bơm.

Áp ngưỡng từng tuần trước khi gộp kết quả để chấm. Với cùng tập người,
giữ lần có nhiều nhà hàng nhất, ưu tiên tuần sớm hơn khi hòa. Ghép một–một
ở Jaccard thành viên 0,80 và yêu cầu có review bơm của chính chiến dịch trong
cửa sổ cảnh báo. Precision gộp bằng số nhóm khớp chia tổng ứng viên. Recall
bằng số nhóm khớp chia tổng nhóm bơm. F1 là trung bình điều hòa của hai tỷ lệ.
Đếm riêng số nhóm đối chứng hợp lệ bị báo nhầm.

## Chọn ngưỡng trước khi kiểm chứng

Trên 6 seed phát triển 2045–2050, mỗi phương pháp thử 12 ngưỡng đã định.
Chọn F1 trung bình cao nhất trong hai kịch bản với recall ít nhất 80% ở từng
kịch bản. Hai cách đầu không có ngưỡng để chọn.

| Phương pháp | Ngưỡng | F1 thông thường | F1 đối chứng toàn 5 sao | F1 trung bình |
|---|---:|---:|---:|---:|
| Giữ toàn bộ | — | 50,3% | 47,4% | 48,8% |
| Quay lại | — | 64,6% | 62,5% | 63,5% |
| Cosine | 0,20 | 77,1% | 71,3% | 74,2% |
| Đồ thị ngẫu nhiên | 25 | 66,7% | 62,1% | 64,4% |
| Kết hợp | 20 | 78,4% | 72,2% | 75,3% |

Chọn **điểm kết hợp với ngưỡng 20** trên bộ phát triển. Ngưỡng 25 cho F1
thông thường cao hơn nhưng recall chỉ còn 77,1%. Khóa lựa chọn trước khi chạy
20 seed 2051–2070. Mỗi seed có 8 nhóm bơm và 2 nhóm đối chứng trên nền
Validation gốc, tổng cộng 160 nhóm bơm và 40 đối chứng mỗi kịch bản.

## Kết quả trên 20 seed mới

### Đối chứng chấm điểm quanh trung bình nhà hàng

| Phương pháp | Khớp / ứng viên | Precision | Recall | F1 | Báo nhầm / 40 |
|---|---:|---:|---:|---:|---:|
| Giữ toàn bộ | 139/378 | 36,8% | 86,9% | 51,7% | 7 |
| Quay lại | 135/253 | 53,4% | 84,4% | 65,4% | 4 |
| Cosine | 125/175 | 71,4% | 78,1% | 74,6% | 7 |
| Đồ thị ngẫu nhiên | 138/241 | 57,3% | 86,3% | 68,8% | 6 |
| Kết hợp | 127/156 | 81,4% | 79,4% | 80,4% | 3 |

Ngưỡng 20 đạt mục tiêu precision và F1. Để đạt recall 80% cần tìm lại 128
nhóm, nhiều hơn kết quả thực tế một nhóm. Giữ nguyên ngưỡng sau khi xem
kết quả. Mức cải thiện precision đi kèm với việc giảm từ 378 xuống 156
ứng viên. Các nhóm nền chưa có kết luận vẫn tính vào mẫu số precision.

Độ phủ review bơm ngay trong tuần giảm từ 47,9% xuống 39,1%. Recall nhà hàng
mục tiêu trung bình theo seed giảm từ 80,8% xuống 76,2%. Nếu chỉ đủ thời gian
xem 10 ứng viên trong mỗi lần mô phỏng, tỷ lệ nhóm tìm lại được khi giữ toàn bộ
là 75,0%, điểm kết hợp là 78,8% và đồ thị ngẫu nhiên là 81,9%. Đây là thứ
hạng tổng hợp sau khi chấm các tuần. Bảng dùng để kiểm tra từng tuần chỉ
xếp các cảnh báo đã có vào cuối tuần đó.

### Đối chứng khó

Kịch bản đầu đổi toàn bộ điểm của đối chứng thành 5 sao và giữ khoảng
thời gian 3–7 ngày. Kịch bản thứ hai cho đối chứng toàn 5 sao kéo dài
7–21 ngày như chiến dịch bơm. Chỉ thử kịch bản thứ hai sau khi chốt ngưỡng.

| Phương pháp | F1 đợt ngắn | Báo nhầm / 40 | F1 đợt dài | Báo nhầm / 40 |
|---|---:|---:|---:|---:|
| Giữ toàn bộ | 48,6% | 35 | 48,0% | 36 |
| Quay lại | 62,0% | 23 | 59,3% | 34 |
| Cosine | 68,9% | 35 | 67,4% | 35 |
| Đồ thị ngẫu nhiên | 63,4% | 35 | 62,3% | 36 |
| Kết hợp | 72,3% | 35 | 70,0% | 35 |

Điểm kết hợp có precision 67,2% với đợt ngắn và 62,6% với đợt dài.
**Vẫn báo nhầm 35/40 nhóm đối chứng** trong cả hai trường hợp. Cải thiện
precision chủ yếu đến từ việc loại bớt cụm khác trên nền. Khi nhiều khách
cùng ghé nhiều nhà hàng và đồng loạt cho điểm cao, cấu trúc đồ thị và số sao
chưa đủ để phân biệt động cơ của họ.

### Độ ổn định và giới hạn

Lấy mẫu lại 20 seed có hoàn lại 10.000 lần. Mỗi lần dùng cùng danh sách
seed cho cả hai phương pháp rồi tính lại các chỉ số gộp. Trong kịch bản
thông thường, chênh lệch của điểm kết hợp so với giữ toàn bộ, tính bằng điểm
phần trăm, có khoảng bootstrap 95% như sau.

| Chỉ số | Chênh lệch | Khoảng 95% |
|---|---:|---:|
| Precision | +44,6 | +40,2 đến +49,7 |
| Recall | −7,5 | −11,88 đến −3,75 |
| F1 | +28,7 | +25,9 đến +31,2 |

Các seed dùng chung nền YelpNYC. Khoảng này chỉ phản ánh biến động do
bơm nhóm trên nền đó. Cụm được phát hiện trước khi tính xác suất đuôi nên
điểm đồ thị ngẫu nhiên không phải xác suất nhóm đang cấu kết. Trên Validation
gốc, điểm kết hợp cao nhất là 19,93. Bảng `weekly_scores.csv` giữ cả 9 cụm
để đối chiếu, không gán nhãn cho nhà hàng. Phần này không dùng Test.

### Bảng số liệu

[Lưới phát triển](../results/graph_ranking_development.csv) ·
[Kết quả từng seed](../results/graph_ranking_by_seed.csv) ·
[Tổng hợp](../results/graph_ranking_summary.csv) ·
[Khoảng bootstrap](../results/graph_ranking_intervals.csv)
