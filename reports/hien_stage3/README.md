# Hiền — Giai đoạn 3 trên YelpZip

Dùng cùng 47,249 review Train và 10,058 review Validation cho mọi cấu hình. Test được loại bằng ranh giới thời gian trước khi đọc nội dung và nhãn. Dùng split do TV5 tạo trong giai đoạn 2. LightGBM và đặc trưng B1 dùng cấu hình TV5, TF-IDF chỉ fit Train.

B3 đạt AP 0.33570, ROC-AUC 0.76809. B1 đạt AP 0.34158. Đây là kết quả trên một split theo thời gian.

Thử lấy trung bình xác suất của B1 và B3 với trọng số bằng nhau. Ứng viên này đạt AP 0.34033, chênh -0.00125 so với B1. Kết quả B3 thuần được giữ riêng trong bảng.

Một thử nghiệm tiếp theo dùng bốn mô hình `only_*`, mỗi mô hình nhận B1 và một khối đặc trưng. Trung bình bốn xác suất với trọng số 25% mỗi mô hình đạt AP 0.34460 (ΔAP +0.00302 so với B1), ROC-AUC 0.77181. Ứng viên này được thử sau khi xem ablation trên cùng tập Validation. Nó cần huấn luyện và chấm cả bốn mô hình.

| Cấu hình | Số cột | AP | ROC-AUC | ΔAP so với B3 |
|---|---:|---:|---:|---:|
| B3 | 571 | 0.33570 | 0.76809 | +0.00000 |
| B1 | 534 | 0.34158 | 0.77107 | +0.00588 |
| only_pair | 540 | 0.34131 | 0.76882 | +0.00560 |
| without_pair | 565 | 0.33803 | 0.76949 | +0.00233 |
| only_group | 542 | 0.34238 | 0.76886 | +0.00668 |
| without_group | 563 | 0.32935 | 0.76890 | -0.00636 |
| only_text | 541 | 0.34160 | 0.77147 | +0.00590 |
| without_text | 564 | 0.33366 | 0.76961 | -0.00204 |
| only_time | 550 | 0.34233 | 0.77237 | +0.00663 |
| without_time | 555 | 0.33756 | 0.76948 | +0.00186 |

B1 là nền chung. only_X thêm riêng khối X vào B1; without_X bỏ khối X khỏi B3. pair là đồng đánh giá, group là các cột cấu trúc fpg_, text là GCS, time là toàn bộ tmp_ (burst, GTW/GD/GETF và cờ bằng chứng). Đây là ablation các cột đầu vào mô hình. Khi bỏ cột cấu trúc nhóm, vẫn cần khai phá ứng viên để tính GCS và thời gian nhóm.

![Ablation](ablation.png)

## Đo khả năng mở rộng

Ba tiến trình Python mới chạy tuần tự trên các tiền tố thời gian 10%, 30%, 100% của Train+Validation, lấy trọn tuần cuối. Mỗi lần đều tạo lại nhóm theo từng tuần bằng bộ khai phá tập đóng TV2. Số review ghi ở bảng là số đầu vào của pipeline. Bước train_B3 ở hai tiền tố nhỏ huấn luyện trên toàn tiền tố; lần đầy đủ chỉ huấn luyện trên Train. Đo thời gian thực và lấy mẫu tổng RSS của Python cùng các tiến trình con (bao gồm Node) mỗi 100 ms. RAM là đỉnh quan sát của cả tiến trình trong bước, gồm dữ liệu đã nạp từ các bước trước; có thể bỏ sót đỉnh ngắn. Cache hệ điều hành không được xóa. Một lần đo mỗi kích thước.

| Lát | Review đã xử lý | Bước | Giây | Peak RSS (MiB) |
|---|---:|---|---:|---:|
| yelpzip | 5777 | read | 1.20 | 345.7 |
| yelpzip | 5777 | pairs | 1.57 | 347.2 |
| yelpzip | 5777 | closed_itemsets | 14.56 | 347.4 |
| yelpzip | 5777 | group_and_GCS | 6.43 | 337.9 |
| yelpzip | 5777 | temporal | 1.14 | 291.9 |
| yelpzip | 5777 | B1_features | 6.13 | 316.2 |
| yelpzip | 5777 | train_B3 | 1.79 | 348.3 |
| yelpzip | 17330 | read | 0.21 | 351.5 |
| yelpzip | 17330 | pairs | 3.81 | 355.7 |
| yelpzip | 17330 | closed_itemsets | 39.02 | 356.0 |
| yelpzip | 17330 | group_and_GCS | 27.29 | 593.7 |
| yelpzip | 17330 | temporal | 3.35 | 405.5 |
| yelpzip | 17330 | B1_features | 20.74 | 478.8 |
| yelpzip | 17330 | train_B3 | 3.64 | 533.4 |
| yelpzip | 57307 | read | 0.39 | 413.7 |
| yelpzip | 57307 | pairs | 14.72 | 422.5 |
| yelpzip | 57307 | closed_itemsets | 158.20 | 418.8 |
| yelpzip | 57307 | group_and_GCS | 68.72 | 1352.3 |
| yelpzip | 57307 | temporal | 18.14 | 589.6 |
| yelpzip | 57307 | B1_features | 59.43 | 1005.5 |
| yelpzip | 57307 | train_B3 | 6.59 | 835.1 |

![Scalability](scalability.png)

GCS dùng `compute_official_gcs_features` của TV3 trên main 75086df. Thời gian group_and_GCS gồm cả gộp đặc trưng nhóm. Ba tiền tố của bộ 67k được đo riêng. Các lát lớn của TV1 chỉ xuất hiện trên biểu đồ sau khi có số đo trực tiếp.

Lần đo các tiền tố 67k có chạy đồng thời sweep TV2 nên thời gian có thể chịu ảnh hưởng do chia sẻ CPU. Khi có các file Parquet của TV1, chạy từng lát bằng `python scripts/hien_stage3.py --dataset <tên_lát>` rồi dựng lại báo cáo. Bước đo dùng phần Train+Validation của từng lát, với ranh giới tuần của TV5.

Tái lập từ thư mục gốc sau khi ingest và chạy phần Hiền giai đoạn 2:

```powershell
foreach ($f in @('0.1','0.3','1')) { .venv/Scripts/python.exe scripts/hien_stage3.py --fraction $f }
.venv/Scripts/python.exe scripts/hien_stage3_report.py
```
