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

Vào Chủ nhật, mỗi phương pháp nhận cùng 30 ngày gần nhất. Chỉ phát cảnh báo
khi có review của thành viên tại một nhà hàng trong nhóm ở tuần đang xét.
Độ phủ chỉ tính review của tuần đó. Các mã nhóm giả lập chỉ dùng khi chấm.

- **LCM tham chiếu** dùng mã khai phá tập phổ biến đóng hiện có của P3.
  Mỗi nhà hàng là một giao dịch trong cửa sổ, tối thiểu hai người và ba giao dịch
  chung. Đây là cấu hình đối chiếu cùng 30 ngày, khác cấu hình mặc định chia
  cửa sổ 28 ngày. Chưa có bảng chính thức từ P3 trên từng bộ đã bơm.
- **Đồ thị** nối hai nhà hàng có ít nhất ba người chung. Mỗi thành phần liên thông
  tạo một nhóm gồm những người xuất hiện trên ít nhất một giao như vậy.
- **Theo sao** tách các cạnh 1–2 và 4–5 sao trước khi tìm nhóm. Giữ nhóm có ít
  nhất ba nhà hàng và ít nhất 85% review nội nhóm cùng chiều, tính cả review
  3 sao và trái chiều trong mẫu số.
- **Lọc mật độ** yêu cầu ít nhất ba nhà hàng và ít nhất 55% cặp người–nhà hàng
  khả dĩ trong nhóm có review. Đếm mỗi cặp một lần.

Sau khi hoàn tất các tuần, gộp cảnh báo trùng hệt tập người và giữ lần có nhiều
nhà hàng nhất, ưu tiên tuần sớm hơn khi hòa. Dùng Jaccard trên tập người và ghép
một–một. Recall nhóm chia số nhóm khớp cho số nhóm bơm. Precision nhóm chia số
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
| LCM tham chiếu | 15/24 | 748 | 6/6 |
| Đồ thị | 20/24 | 354 | 6/6 |
| Đồ thị lọc mật độ | 18/24 | 62 | 6/6 |
| Theo sao | 21/24 | 134 | 1/6 |
| Theo sao và lọc mật độ | 21/24 | 49 | 1/6 |

Chọn **theo sao và lọc mật độ** để giảm số cảnh báo cần xem xét. Trên ba seed này,
tỷ lệ review bơm được nhận ra ngay trong tuần giảm từ 55,5% xuống 47,8% so với
chỉ tách theo sao. Việc phát hiện nhóm muộn không thay đổi kết quả các tuần trước.

Quét Jaccard từ 0,20 đến 0,90 cách 0,05 trên ba seed hiệu chỉnh. Chọn ngưỡng
tối đa hóa trung bình F1 vi mô của thành viên với recall nhóm ít nhất 50%.
Nếu hòa, ưu tiên recall cao hơn rồi ngưỡng lớn hơn. Kết quả là **0,80**.
Đây là tiêu chí đối chiếu thành viên sau khi phát hiện. Các phương pháp cùng
được chấm thêm ở 0,50 vì 0,80 được chọn theo phương pháp cuối của P5.


## Kết quả trên tám seed mới

Ở Jaccard 0,80, **P5 tìm lại 57/64 nhóm, gồm 23/24 nhóm dìm điểm và
34/40 nhóm nâng điểm**. Trong số 335 cặp nhóm–nhà hàng mục tiêu, 280 cặp
được tìm lại (83,6%). Nhóm không khớp được tính là bỏ sót toàn bộ nhà hàng của nhóm.
Bảy nhóm bị bỏ sót gồm sáu nhóm nâng điểm và một nhóm dìm điểm. Ba trong
bảy nhóm này có thể ghép được ở ngưỡng 0,50.

| Phương pháp | Nhóm khớp / ứng viên | Precision gộp | Recall nhóm | Đối chứng bị báo nhầm | Phủ review bơm trong tuần |
|---|---:|---:|---:|---:|---:|
| LCM tham chiếu | 5/1.939 | 0,26% | 7,8% | 11/16 | 49,9% |
| Đồ thị | 50/964 | 5,2% | 78,1% | 13/16 | 58,1% |
| Đồ thị lọc mật độ | 50/163 | 30,7% | 78,1% | 13/16 | 35,2% |
| Theo sao | 57/384 | 14,8% | 89,1% | 1/16 | 52,9% |
| Theo sao và lọc mật độ | 57/156 | 36,5% | 89,1% | 1/16 | 47,8% |

Precision gộp dùng tổng số khớp chia tổng ứng viên qua các seed. File
`summary.csv` lấy trung bình từng seed, nên precision trung bình của phương pháp
cuối là 36,8%. Độ phủ trong bảng là trung bình từng seed. P5 giữ được số nhóm khớp
khi lọc mật độ, nhưng mất khoảng 5,1 điểm phần trăm độ phủ review bơm trong tuần.

| Seed | Nhóm khớp / 8 | Ứng viên | Báo nhầm / 2 | Recall nhà hàng mục tiêu |
|---|---:|---:|---:|---:|
| 2029 | 7 | 19 | 0 | 88,1% |
| 2030 | 7 | 20 | 0 | 75,0% |
| 2031 | 8 | 23 | 0 | 91,3% |
| 2032 | 7 | 19 | 0 | 78,6% |
| 2033 | 8 | 17 | 0 | 95,2% |
| 2034 | 7 | 20 | 1 | 84,6% |
| 2035 | 6 | 20 | 0 | 71,4% |
| 2036 | 7 | 18 | 0 | 84,2% |

Khi xếp theo số nhà hàng giảm dần, rồi theo số thành viên, P5 cuối tìm lại
75,0% nhóm trong top 10 và 89,1% trong cả top 20 và top 50. Đây là cách xếp
sau khi tổng hợp các tuần. Trung bình theo seed, precision, recall và F1 vi mô
của thành viên lần lượt là 99,4%, 88,5% và 93,5%. Precision thành viên chỉ xét
ứng viên đã ghép, còn recall tính cả thành viên các nhóm bị bỏ sót.

### Độ nhạy với cách chấm và hành vi khách hợp lệ

| Phương pháp | Khớp tại 0,50 | Báo nhầm tại 0,50 | Báo nhầm khi đối chứng toàn 5 sao tại 0,80 |
|---|---:|---:|---:|
| LCM tham chiếu | 43/64 | 16/16 | 11/16 |
| Đồ thị | 59/64 | 14/16 | 13/16 |
| Đồ thị lọc mật độ | 53/64 | 14/16 | 13/16 |
| Theo sao | 63/64 | 5/16 | 15/16 |
| Theo sao và lọc mật độ | 60/64 | 4/16 | 15/16 |

LCM thường tìm được tập con của nhóm. Số nhóm ghép được tăng từ 5 lên 43
khi hạ ngưỡng. Khác biệt giữa các phương pháp vì thế phụ thuộc nhiều vào mức
trùng thành viên yêu cầu. P5 theo sao còn dùng thêm dữ liệu đánh giá sao,
nên không thể quy toàn bộ chênh lệch cho cấu trúc đồ thị.

**Điểm yếu lớn nhất là các đợt tăng hợp lệ có nhiều đánh giá cùng chiều.**
Bộ sinh mặc định cho nhóm bơm toàn 1–2 hoặc 4–5 sao, còn nhóm đối chứng
có điểm dao động quanh trung bình nhà hàng. Giữ nguyên người, địa điểm và ngày,
chỉ đổi điểm đối chứng thành 5 sao làm số báo nhầm của P5 cuối tăng từ 1 lên
15 trong 16 nhóm. Cả hai kịch bản vẫn khớp 57/64 nhóm bơm. Không điều chỉnh lại
quy tắc trên tám seed này.

## Độ phủ trên Validation gốc và giới hạn

Trên 54.786 review gốc, P5 cuối có 9 tập thành viên khác nhau, phủ **46 review
(0,084%)** tại tuần đăng. Đồ thị ban đầu phủ 1.193 review, còn LCM tham chiếu
phủ 408. Trong 25 nhà hàng xuất hiện trong cảnh báo P5, mã `3745` và `4698`
cùng xuất hiện ở 3 tuần mỗi nơi, mã `3237` ở 2 tuần. Cửa sổ 30 ngày chồng lấn,
nên nhiều tuần có thể phản ánh cùng một đợt hoạt động. Các mã này chỉ giúp
chọn trường hợp để kiểm tra. Không có bằng chứng xác nhận hành vi bơm thực tế.

Các seed dùng chung nền YelpNYC, chỉ thay đổi nhóm bơm. Số đối chứng còn ít.
Phương pháp dễ bỏ qua chiến dịch chỉ nhắm một nhà hàng hoặc đánh giá lẫn nhiều
mức sao. Nên dùng kết quả để ưu tiên xem xét nhóm và giữ riêng bảy đặc trưng
bước 3 cho bước ghép mô hình. Chưa đánh giá trên Test.

[Xem lệnh tái lập và các bảng kết quả](../docs/restaurant_graph_features.md).
