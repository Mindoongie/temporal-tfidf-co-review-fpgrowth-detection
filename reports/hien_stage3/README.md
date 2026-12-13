# Hiền — Giai đoạn 3 trên YelpZip

Dùng cùng 47,249 review Train và 10,058 review Validation cho mọi cấu hình. Test được loại bằng ranh giới thời gian trước khi đọc nội dung và nhãn. Dùng split do TV5 tạo trong giai đoạn 2. LightGBM và đặc trưng B1 dùng cấu hình TV5, TF-IDF chỉ fit Train.

B3 đạt AP 0.33915, ROC-AUC 0.76862. B1 đạt AP 0.34158. Đây là kết quả trên một split theo thời gian.

| Cấu hình | Số cột | AP | ROC-AUC | ΔAP so với B3 |
|---|---:|---:|---:|---:|
| B3 | 568 | 0.33915 | 0.76862 | +0.00000 |
| B1 | 534 | 0.34158 | 0.77107 | +0.00243 |
| only_pair | 540 | 0.34131 | 0.76882 | +0.00216 |
| without_pair | 562 | 0.33405 | 0.77184 | -0.00509 |
| only_group | 542 | 0.34238 | 0.76886 | +0.00323 |
| without_group | 560 | 0.33335 | 0.76943 | -0.00580 |
| only_text | 538 | 0.34158 | 0.76972 | +0.00244 |
| without_text | 564 | 0.33366 | 0.76961 | -0.00549 |
| only_time | 550 | 0.34233 | 0.77237 | +0.00319 |
| without_time | 552 | 0.33761 | 0.76959 | -0.00153 |

B1 là nền chung. only_X thêm riêng khối X vào B1; without_X bỏ khối X khỏi B3. pair là đồng đánh giá, group là các cột cấu trúc fpg_, text là GCS, time là toàn bộ tmp_ (burst, GTW/GD/GETF và cờ bằng chứng). Đây là ablation các cột đầu vào mô hình. Khi bỏ cột cấu trúc nhóm, vẫn cần khai phá ứng viên để tính GCS và thời gian nhóm.

![Ablation](ablation.png)

## Đo khả năng mở rộng

Ba tiến trình Python mới chạy tuần tự trên các tiền tố thời gian 10%, 30%, 100% của Train+Validation, lấy trọn tuần cuối. Mỗi lần đều tạo lại nhóm theo từng tuần bằng bộ khai phá tập đóng TV2. Số review ghi ở bảng là số đầu vào của pipeline. Bước train_B3 ở hai tiền tố nhỏ huấn luyện trên toàn tiền tố; lần đầy đủ chỉ huấn luyện trên Train. Đo thời gian thực và lấy mẫu tổng RSS của Python cùng các tiến trình con (bao gồm Node) mỗi 100 ms. RAM là đỉnh quan sát của cả tiến trình trong bước, gồm dữ liệu đã nạp từ các bước trước; có thể bỏ sót đỉnh ngắn. Cache hệ điều hành không được xóa. Một lần đo mỗi kích thước.

| Review | Bước | Giây | Peak RSS (MiB) |
|---:|---|---:|---:|
| 5777 | read | 2.32 | 343.6 |
| 5777 | pairs | 2.55 | 345.4 |
| 5777 | closed_itemsets | 26.33 | 345.7 |
| 5777 | group_and_GCS | 8.34 | 234.9 |
| 5777 | temporal | 2.10 | 279.3 |
| 5777 | B1_features | 10.97 | 308.1 |
| 5777 | train_B3 | 2.75 | 341.9 |
| 17330 | read | 0.37 | 363.7 |
| 17330 | pairs | 7.15 | 368.2 |
| 17330 | closed_itemsets | 59.77 | 368.5 |
| 17330 | group_and_GCS | 24.05 | 356.5 |
| 17330 | temporal | 4.18 | 406.0 |
| 17330 | B1_features | 30.25 | 473.9 |
| 17330 | train_B3 | 5.77 | 516.8 |
| 57307 | read | 0.69 | 394.7 |
| 57307 | pairs | 24.68 | 394.1 |
| 57307 | closed_itemsets | 225.89 | 319.0 |
| 57307 | group_and_GCS | 67.92 | 519.7 |
| 57307 | temporal | 23.16 | 580.4 |
| 57307 | B1_features | 84.97 | 1006.4 |
| 57307 | train_B3 | 8.77 | 823.4 |

![Scalability](scalability.png)

GCS dùng bộ tham chiếu HashingVectorizer của main. Chưa có stage LSH trong pipeline nên runtime/RAM LSH hiện chưa đo được. Chưa có YelpNYC trong lần chạy này.

Tái lập từ thư mục gốc sau khi ingest và chạy phần Hiền giai đoạn 2:

```powershell
foreach ($f in @('0.1','0.3','1')) { .venv/Scripts/python.exe scripts/hien_stage3.py --fraction $f }
.venv/Scripts/python.exe scripts/hien_stage3_report.py
```
