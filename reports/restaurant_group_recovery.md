# Tìm lại nhóm đồng đánh giá và nhà hàng mục tiêu trên YelpNYC

## Câu hỏi

Khi nhiều người cùng đánh giá một số nhà hàng, phương pháp nào tìm lại được
nhóm bơm giả lập và ít báo nhầm các đợt tăng hợp lệ? Nếu giữ lại ít cảnh báo
hơn, ta bỏ sót bao nhiêu review và nhà hàng mục tiêu?

## Thiết kế thí nghiệm

Dùng 247.270 review Train để tạo lịch sử và 54.786 review Validation làm nền.
Mỗi seed thêm 8 nhóm gồm 3 nhóm dìm điểm, 5 nhóm nâng điểm và thêm 2 nhóm đối chứng
hợp lệ. Mỗi nhóm có 5–8 tài khoản cũ, nhắm đến 4–7 nhà hàng. Người tham gia
chỉ đánh giá một phần các nhà hàng. Đối chứng có thể cùng ghé nhiều nơi và
đăng bài dồn dập hơn nhóm bơm. Không dùng nhãn Yelp.

Các bảng dưới đây dùng kết quả sau khi cố định thứ tự lấy mẫu theo mã người dùng
và mã nhà hàng. Trước đó, cùng seed có thể sinh nhóm khác nếu thứ tự dòng thay đổi.
Đã chạy lại cả 11 seed với dữ liệu xáo trong ngày và thay toàn bộ `review_id`.
Các review bơm và bảng nhóm giả lập trùng khớp ở từng seed.

Vào Chủ nhật, mỗi phương pháp nhận cùng 30 ngày gần nhất, trừ P3 chính thức dùng
toàn bộ lịch sử. Chỉ phát cảnh báo
khi có review của thành viên tại một nhà hàng trong nhóm ở tuần đang xét.
Độ phủ chỉ tính review của tuần đó. Các mã nhóm giả lập chỉ dùng khi chấm.

- **P3 chính thức** chạy đúng cấu hình tạo `feat_patterns` và bảng nhóm của P3
  ([báo cáo P3](patterns.md)) trên từng bộ đã bơm. Giao dịch là nhà hàng trong cửa sổ
  28 ngày, nhóm gồm từ hai người cùng có mặt trong ít nhất ba giao dịch. Bảng nhóm P3 lưu
  sẵn tính trên dữ liệu gốc, không chứa nhóm bơm, nên phải khai phá lại.
- **LCM tham chiếu** dùng mã khai phá tập phổ biến đóng hiện có của P3.
  Mỗi nhà hàng là một giao dịch trong cửa sổ, tối thiểu hai người và ba giao dịch
  chung. Đây là cấu hình đối chiếu có cùng 30 ngày dữ liệu với đồ thị, để chênh lệch
  không đến từ độ dài lịch sử.
- **Đồ thị** nối hai nhà hàng có ít nhất ba người chung. Mỗi thành phần liên thông
  tạo một nhóm gồm những người xuất hiện trên ít nhất một giao như vậy.
- **Theo sao** tách các cạnh 1–2 và 4–5 sao trước khi tìm nhóm. Giữ nhóm có ít
  nhất ba nhà hàng và ít nhất 85% review nội nhóm cùng chiều, tính cả review
  3 sao và trái chiều trong mẫu số.
- **Lọc mật độ** yêu cầu ít nhất ba nhà hàng và ít nhất 55% cặp người–nhà hàng
  khả dĩ trong nhóm có review. Đếm mỗi cặp một lần.

Sau khi hoàn tất các tuần, gộp cảnh báo trùng hệt tập người và giữ lần có nhiều
nhà hàng nhất, ưu tiên tuần sớm hơn khi hòa. Khi chấm, một cặp chỉ hợp lệ nếu
Jaccard thành viên đạt ngưỡng và có review của chính chiến dịch trong cửa sổ
của cảnh báo. Chỉ tính nhà hàng có review bơm trong phần bằng chứng đó.
Ghép một–một để tối đa số cặp hợp lệ, sau đó tối đa tổng Jaccard.
Recall nhóm chia số nhóm khớp cho số nhóm bơm. Precision nhóm chia số
nhóm khớp cho toàn bộ nhóm ứng viên, kể cả nhóm có sẵn trên nền. Tỷ lệ báo nhầm
đo riêng trên các nhóm đối chứng. Một cụm ngoài kịch bản bơm có thể là hành vi
thật chưa rõ nguyên nhân, nên precision ở đây chỉ đo khả năng tìm lại nhóm bơm.

## Vòng tự đánh giá trên seed 2026–2028

Giữ ngưỡng ghép 0,50 trong lúc kiểm tra lỗi. Đồ thị ban đầu tìm thấy cả
6 nhóm đối chứng. Bổ sung chiều sao giúp giảm báo nhầm. Trên nền gốc, các
thành phần liên thông vẫn có thể nối tới 50 người qua 17 nhà hàng dù chỉ
một phần trong số đó cùng ghé nhiều nơi. Vì vậy thử thêm điều kiện mật độ.

| Phiên bản | Nhóm tìm lại | Ứng viên | Báo nhầm |
|---|---:|---:|---:|
| P3 chính thức | 10/24 | 673 | 5/6 |
| LCM tham chiếu | 15/24 | 758 | 6/6 |
| Đồ thị | 19/24 | 353 | 6/6 |
| Đồ thị lọc mật độ | 17/24 | 63 | 6/6 |
| Theo sao | 21/24 | 135 | 3/6 |
| Theo sao và lọc mật độ | 21/24 | 50 | 3/6 |

Chọn **theo sao và lọc mật độ** để giảm số cảnh báo cần xem xét. Trên ba seed này,
tỷ lệ review bơm được nhận ra ngay trong tuần giảm từ 55,1% xuống 47,5% so với
chỉ tách theo sao. Việc phát hiện nhóm muộn không thay đổi kết quả các tuần trước.

Quét Jaccard từ 0,20 đến 0,90 cách 0,05 trên ba seed hiệu chỉnh. Chọn ngưỡng
tối đa hóa trung bình F1 vi mô của thành viên với recall nhóm ít nhất 50%.
Nếu hòa, ưu tiên recall cao hơn rồi ngưỡng lớn hơn. Kết quả là **0,80**.
Đây là tiêu chí đối chiếu thành viên sau khi phát hiện. Các phương pháp cùng
được chấm thêm ở 0,50 vì 0,80 được chọn theo phương pháp cuối của P5.


## Kết quả trên tám seed mới

Ở Jaccard 0,80, **P5 tìm lại 59/64 nhóm, gồm 23/24 nhóm dìm điểm và
36/40 nhóm nâng điểm**. Trong số 336 cặp nhóm–nhà hàng mục tiêu, 287 cặp
được tìm lại (85,4%). Nhóm không khớp được tính là bỏ sót toàn bộ nhà hàng của nhóm.
Năm nhóm bị bỏ sót gồm bốn nhóm nâng điểm và một nhóm dìm điểm. Hai trong
năm nhóm này có thể ghép được ở ngưỡng 0,50.

| Phương pháp | Nhóm khớp / ứng viên | Precision gộp | Recall nhóm | Đối chứng bị báo nhầm | Phủ review bơm trong tuần |
|---|---:|---:|---:|---:|---:|
| P3 chính thức | 3/1.739 | 0,17% | 4,7% | 11/16 | 39,0% |
| LCM tham chiếu | 7/1.929 | 0,36% | 10,9% | 13/16 | 51,1% |
| Đồ thị | 52/959 | 5,4% | 81,3% | 14/16 | 58,2% |
| Đồ thị lọc mật độ | 52/170 | 30,6% | 81,3% | 14/16 | 38,8% |
| Theo sao | 59/377 | 15,6% | 92,2% | 4/16 | 52,7% |
| Theo sao và lọc mật độ | 59/152 | 38,8% | 92,2% | 4/16 | 48,4% |

Precision gộp dùng tổng số khớp chia tổng ứng viên qua các seed. File
`summary.csv` lấy trung bình từng seed, nên precision trung bình của phương pháp
cuối là 39,2%. Độ phủ trong bảng là trung bình từng seed. P5 giữ được số nhóm khớp
khi lọc mật độ, nhưng mất khoảng 4,3 điểm phần trăm độ phủ review bơm trong tuần.

| Seed | Nhóm khớp / 8 | Ứng viên | Báo nhầm / 2 | Recall nhà hàng mục tiêu |
|---|---:|---:|---:|---:|
| 2029 | 7 | 16 | 1 | 77,5% |
| 2030 | 7 | 20 | 1 | 72,7% |
| 2031 | 8 | 23 | 1 | 93,5% |
| 2032 | 7 | 20 | 0 | 88,4% |
| 2033 | 8 | 17 | 0 | 92,9% |
| 2034 | 7 | 20 | 1 | 80,0% |
| 2035 | 8 | 18 | 0 | 93,0% |
| 2036 | 7 | 18 | 0 | 84,2% |

Khi xếp theo số nhà hàng giảm dần, rồi theo số thành viên, P5 cuối tìm lại
75,0% nhóm trong top 10 và 92,2% trong cả top 20 và top 50. Đây là cách xếp
sau khi tổng hợp các tuần. Trung bình theo seed, precision, recall và F1 vi mô
của thành viên lần lượt là 99,0%, 91,1% và 94,8%. Precision thành viên chỉ xét
ứng viên đã ghép, còn recall tính cả thành viên các nhóm bị bỏ sót.

### Độ nhạy với cách chấm và hành vi khách hợp lệ

| Phương pháp | Khớp tại 0,50 | Báo nhầm tại 0,50 | Báo nhầm khi đối chứng toàn 5 sao tại 0,80 |
|---|---:|---:|---:|
| P3 chính thức | 30/64 | 15/16 | 11/16 |
| LCM tham chiếu | 45/64 | 16/16 | 13/16 |
| Đồ thị | 57/64 | 14/16 | 14/16 |
| Đồ thị lọc mật độ | 54/64 | 14/16 | 14/16 |
| Theo sao | 61/64 | 5/16 | 14/16 |
| Theo sao và lọc mật độ | 61/64 | 5/16 | 14/16 |

**So với cách tìm nhóm chính thức của P3, P5 tìm lại nhiều nhóm hơn và ít báo nhầm hơn
ở cả hai ngưỡng chấm:** 59 so với 3 nhóm ở 0,80 và 61 so với 30 nhóm ở 0,50. P3 đòi các
thành viên cùng có mặt ở ít nhất ba giao dịch, trong khi mỗi người trong nhóm bơm chỉ
đánh giá một phần nhà hàng, nên P3 thường chỉ ra cặp hoặc nhóm con. P3 được thiết kế để
mô tả nhóm hay review cùng nhau, không phải để dò chiến dịch, và không dùng số sao.
Khi đối chứng toàn 5 sao, P5 mất lợi thế về báo nhầm (14/16 so với 11/16).

LCM tham chiếu cũng thường tìm được tập con của nhóm. Số nhóm ghép được tăng từ 7 lên 45
khi hạ ngưỡng. Khác biệt giữa các phương pháp vì thế phụ thuộc nhiều vào mức
trùng thành viên yêu cầu. P5 theo sao còn dùng thêm dữ liệu đánh giá sao,
nên không thể quy toàn bộ chênh lệch cho cấu trúc đồ thị.

**Điểm yếu lớn nhất là các đợt tăng hợp lệ có nhiều đánh giá cùng chiều.**
Bộ sinh mặc định cho nhóm bơm toàn 1–2 hoặc 4–5 sao, còn nhóm đối chứng
có điểm dao động quanh trung bình nhà hàng. Giữ nguyên người, địa điểm và ngày,
chỉ đổi điểm đối chứng thành 5 sao làm số báo nhầm của P5 cuối tăng từ 4 lên
14 trong 16 nhóm. Cả hai kịch bản vẫn khớp 59/64 nhóm bơm. Không điều chỉnh lại
quy tắc trên tám seed này.

## Kiểm tra mức ưu tiên trên seed 2037–2044

Sau khi thấy nhiều báo nhầm với khách cùng chấm 5 sao, nhóm thử đánh dấu
`recurring` khi ít nhất hai thành viên có review ở các nhà hàng trong cụm
cả trong tuần đang xét và trước tuần đó, cùng thuộc cửa sổ 30 ngày. Giữ
nguyên ngưỡng ghép 0,80 và dùng tám seed riêng để kiểm tra quy tắc này.

Khi áp lại trên seed 2029–2036 đã xem trước đó, nhóm ưu tiên tìm lại 52/64
nhóm bơm, báo nhầm 3/16 đối chứng thông thường và 7/16 đối chứng toàn 5 sao.
Bảng dưới đây chỉ dùng seed 2037–2044 để kiểm tra độc lập với lần xem trước.

| Đối chứng | Phạm vi xét | Tìm lại / 64 | Ứng viên | Precision gộp | Báo nhầm / 16 |
|---|---|---:|---:|---:|---:|
| Điểm thông thường | Theo sao và lọc mật độ | 55 | 146 | 37,7% | 1 |
| Điểm thông thường | Chỉ nhóm ưu tiên | 54 | 99 | 54,5% | 1 |
| Toàn 5 sao | Theo sao và lọc mật độ | 55 | 162 | 34,0% | 15 |
| Toàn 5 sao | Chỉ nhóm ưu tiên | 54 | 107 | 50,5% | 10 |

Với đối chứng toàn 5 sao, nếu chỉ xét nhóm ưu tiên thì giảm 5 báo nhầm nhưng
bỏ sót thêm một nhóm dìm điểm. Khi điểm đối chứng thông thường, số báo nhầm
không đổi. Tỷ lệ review bơm được nhận ra trong tuần giảm từ 47,8% xuống 40,6%.
Vì vậy bảng cảnh báo giữ tất cả các nhóm và dùng cờ này để sắp thứ tự xem xét.
Đối chứng giả lập thường diễn ra trong ít ngày hơn chiến dịch bơm, nên kết quả
có thể phụ thuộc vào cách tạo dữ liệu. Cần kiểm chứng thêm với đợt tăng hợp lệ
kéo dài qua nhiều tuần.

## Độ phủ trên Validation gốc và giới hạn

Trên 54.786 review gốc, P5 cuối có 9 tập thành viên khác nhau, phủ **46 review
(0,084%)** tại tuần đăng. Trong đó 4 nhóm được ưu tiên, phủ 20 review.
Đồ thị ban đầu phủ 1.193 review, LCM tham chiếu
phủ 408 và P3 chính thức phủ 369. Trong 25 nhà hàng xuất hiện trong cảnh báo P5, mã `3745` và `4698`
cùng xuất hiện ở 3 tuần mỗi nơi, mã `3237` ở 2 tuần. Cửa sổ 30 ngày chồng lấn,
nên nhiều tuần có thể phản ánh cùng một đợt hoạt động. Các mã này chỉ giúp
chọn trường hợp để kiểm tra. Không có bằng chứng xác nhận hành vi bơm thực tế.

Các seed dùng chung nền YelpNYC, chỉ thay đổi nhóm bơm. Số đối chứng còn ít.
Phương pháp dễ bỏ qua chiến dịch chỉ nhắm một nhà hàng hoặc đánh giá lẫn nhiều
mức sao. Nên dùng kết quả để ưu tiên xem xét nhóm và giữ riêng bảy đặc trưng
bước 3 cho bước ghép mô hình. Chưa đánh giá trên Test.

### Bảng số liệu

[Kết quả từng seed](../results/graph_recovery_by_seed.csv) ·
[Tổng hợp](../results/graph_recovery_summary.csv) ·
[Quét ngưỡng ghép](../results/graph_recovery_tau_curve.csv) ·
[Mức ưu tiên](../results/graph_recovery_priority_by_seed.csv) ·
[Độ phủ](../results/graph_recovery_coverage.csv) ·
[Nhà hàng cần xem xét](../results/graph_recovery_restaurant_alerts.csv)

[Xem lệnh tái lập và ý nghĩa các bảng](../docs/restaurant_graph_features.md).
