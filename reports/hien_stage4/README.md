# Hiền (TV4) · Hành vi thời gian và khả năng mở rộng

Báo cáo sử dụng cấu hình B3 tích hợp trên `main` tại commit `3ff5592`. B3 dùng LightGBM với 571 cột, gồm nền B1, đồng đánh giá theo cặp, cấu trúc nhóm, GCS chính thức của TV3 và hành vi thời gian. Phần ablation dùng 47.249 review Train và 10.058 review Validation của YelpZip. Việc khóa cấu hình và chạy Test cuối thuộc TV1. Các số dưới đây phục vụ phần báo cáo của TV4 trước khi TV1 xác nhận cấu hình cuối.

## Hành vi thời gian

Pipeline chấm cả lô vào cuối ngày Chủ nhật (UTC). Tại mốc đó, đặc trưng thời gian dùng các review đã quan sát đến hết tuần và phiên bản mới nhất của mỗi nhóm ứng viên đã khai phá đến mốc chấm. Do đó, review đầu tuần có thể dùng bằng chứng xuất hiện muộn hơn trong cùng tuần. Đây là bài toán chấm theo lô. [Mã tính đặc trưng](../../src/group-temporal.mjs) · [Cấu hình](../../configs/temporal-stage2.json)

Với một nhóm ứng viên và một sản phẩm hỗ trợ, giữ review mới nhất của mỗi người dùng tại mốc chấm. Nếu trùng thời gian, chọn review có mã lớn hơn theo thứ tự chuỗi. Chỉ tính chỉ số khi có ít nhất hai thành viên nhóm đã review sản phẩm. Gọi $t_1$ và $t_2$ là thời điểm sớm nhất và muộn nhất trong các review thành viên vừa chọn, $t_0$ là thời điểm review đầu tiên của sản phẩm trong toàn bộ lịch sử quan sát. Hiệu hai thời điểm tính bằng ngày.

| Chỉ số | Công thức ở cấp nhóm–sản phẩm | Diễn giải |
|---|---|---|
| GTW | $\max(0,1-(t_2-t_1)/30)$ | Các thành viên review càng sát nhau, điểm càng cao. Khoảng cách từ 30 ngày trở lên cho điểm 0. |
| GD | $\lvert\bar r_{\mathrm{trong}}-\bar r_{\mathrm{ngoài}}\rvert/4$ | So sánh điểm sao trung bình của thành viên với người ngoài nhóm trên cùng sản phẩm. Mẫu số 4 là độ rộng thang 1–5 sao. |
| GETF | $\max(0,1-(t_2-t_0)/180)$ | Điểm cao khi cả nhóm xuất hiện sớm trong lịch sử review của sản phẩm. Review đầu tiên là mốc thay thế cho ngày mở bán. |

Ở cấp nhóm, lấy giá trị lớn nhất qua các sản phẩm đủ điều kiện cho từng chỉ số. GD chỉ gộp các sản phẩm có người đánh giá ngoài nhóm. Ở cấp review, xét các nhóm chứa tác giả và có sản phẩm tương ứng đủ điều kiện, rồi tính cả giá trị lớn nhất lẫn trung bình của điểm nhóm. Khi thiếu bằng chứng, pipeline ghi 0 kèm cờ `tmp_no_group_evidence` hoặc `tmp_gd_missing`. Hai cờ này giúp phân biệt một review chưa có nhóm hoặc chưa có đối chứng với một giá trị 0 quan sát được.

Để phát hiện **đột biến số review**, đếm số review sản phẩm trong một ngày và so với trung bình cộng ba độ lệch chuẩn của bảy cửa sổ một ngày liền trước. Cờ bật khi có đủ lịch sử tám ngày, số đếm đạt ít nhất 3 và vượt ngưỡng trên. Khi chấm cuối tuần, chọn ngày ưu tiên theo cờ, tiếp theo là độ vượt trung bình và số đếm. Một đợt khách thật cùng ghé nhà hàng cũng có thể tạo tín hiệu này. Các chỉ số mô tả hành vi của nhóm ứng viên, còn nhãn Yelp phản ánh quyết định của bộ lọc.

## Ablation trên Validation

![AP khi thêm từng khối vào B1 và bỏ từng khối khỏi B3](ablation.png)

Thêm riêng khối thời gian vào B1 đưa AP từ **0,34158 lên 0,34233**. Bỏ khối thời gian khỏi B3 cũng làm AP tăng, từ **0,33570 lên 0,33756**. Hai phép thử trả lời hai câu hỏi khác nhau vì các cột đầu vào còn lại khác nhau. Chênh lệch này đo trên một lần chia theo thời gian. Nó chưa cho phép quy tác động cho riêng GTW, GD hay GETF vì khối thời gian còn chứa đặc trưng đột biến và các cờ bằng chứng. [Bảng đủ 10 cấu hình](../hien_stage3/ablation.csv)

Ứng viên lấy trung bình xác suất của bốn mô hình, mỗi mô hình dùng B1 và một khối, đạt **AP 0,34460**. Ứng viên này được thử sau khi xem ablation trên cùng Validation. Đường chi phí huấn luyện dưới đây đo một mô hình B3 ghép cột. [Kết quả phối hợp mô hình](../hien_stage3/blend_validation.csv)

## Thời gian và Peak RAM

![Thời gian và Peak RSS theo bước pipeline trên ba tiền tố](scalability_tv4.png)

Ba điểm đo của TV4 gồm 5.777, 17.330 và 57.307 review, lấy trọn tuần cuối của mỗi tiền tố. Trên 57.307 review, **khai phá nhóm theo tuần mất nhiều thời gian nhất** (158,20 giây). **Gộp nhóm và tính GCS dùng nhiều bộ nhớ nhất** (1.352,3 MiB RSS, 68,72 giây). Riêng bước tính đặc trưng thời gian mất 18,14 giây và đạt 589,6 MiB. Huấn luyện B3 trên 47.249 review mất 6,59 giây. RSS được lấy mẫu mỗi 100 ms trên cả cây tiến trình và bao gồm dữ liệu đã nạp ở các bước trước. Mỗi kích thước có một lần đo trong khi sweep TV2 cũng chạy trên máy. [Số đo theo bước](../hien_stage3/README.md)

GCS trong B3 tính độ tương đồng của các thành viên đã có nhóm. TV3 còn đo riêng tác vụ tìm ứng viên gần trùng bằng LSH. Trên 47.249 văn bản, tác vụ này mất 37,09 giây và sinh 206 cặp ứng viên. Bảng TV3 chỉ ghi thời gian cho phép đo đó. [Số đo LSH](../yelpzip_text_stage3/lsh_scaling.csv)

![Thời gian và Peak RSS trên bốn lát thực do TV2 đo](scalability_tv2.png)

Hình trên dùng số đo TV2 đã công bố cho từng bước chạy trong tiến trình riêng trên toàn lát. Trên 608.458 review, khai phá một lần ở mốc cuối hoàn tất trong 27,8 giây, còn tính đặc trưng cặp theo tuần mất 625,9 giây. Khai phá một lần chỉ dựng nhóm cho mốc cuối. B3 theo tuần cần lặp việc này tại nhiều mốc để giữ đúng lịch sử quan sát.

| Review trong lát | Mốc tuần đã xong | Giây đã chạy trước khi dừng | Peak RSS đến lúc dừng (MiB) |
|---:|---:|---:|---:|
| 254.095 | 505/509 | 1.200,4 | 347 |
| 354.363 | 475/526 | 1.200,5 | 399 |
| 608.458 | 416/526 | 1.200,4 | 473 |

Dấu × biểu diễn thời điểm dừng vì giới hạn 20 phút và RSS quan sát đến lúc đó. Cả ba lần đều dừng do thời gian. Trần mới cho bước tuần là 7.200 giây. Máy thực hiện báo cáo hiện chỉ có Parquet 67k, nên số đo đầy đủ của TV4 trên ba lát lớn vẫn chờ dữ liệu TV1. [Nhật ký kết quả TV2](../tv2_stage3_scale.md) · [Danh mục lát TV1](../tv1_stage3_slices.md)

## Tái lập

Từ thư mục gốc, chạy `python scripts/hien_stage4_figures.py` để dựng lại ba hình từ kết quả đã lưu trong repo. Để đo TV4 trên một lát mới, đặt file của TV1 tại `data/interim/<tên_lát>/reviews.parquet` rồi chạy `python scripts/hien_stage3.py --dataset <tên_lát>`. Số review thực sự được xử lý là kích thước Train + Validation của lát đó.
