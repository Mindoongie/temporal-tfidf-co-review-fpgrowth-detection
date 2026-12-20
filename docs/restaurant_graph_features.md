# Quan hệ giữa các nhà hàng qua người đánh giá chung

Một nhà hàng có bao nhiêu người đánh giá mới và họ còn đánh giá những nhà hàng nào?
Mỗi review nhận thống kê của nhà hàng tại Chủ nhật T của tuần đăng. Cửa sổ gồm
30 ngày từ T−29 đến T, tính cả hai đầu. Một người chỉ tạo một cạnh với mỗi nhà hàng
trong cửa sổ. Lịch sử xuất hiện lần đầu được giữ lại khi cạnh hết hạn.

Gọi U là tập người đánh giá nhà hàng đang xét, V là tập tương ứng của một nhà hàng khác.

| Cột | Cách tính |
|---|---|
| `gra_reviewers_30d` | Số người trong U. |
| `gra_new_reviewer_ratio_30d` | Tỷ lệ người trong U lần đầu xuất hiện trên toàn bộ dữ liệu quan sát trong 30 ngày này. |
| `gra_max_shared_30d` | Số người chung lớn nhất giữa U và V. |
| `gra_max_jaccard_30d` | Giá trị lớn nhất của kích thước giao chia cho kích thước hợp giữa U và V. |
| `gra_peer_count_30d` | Số nhà hàng khác có ít nhất hai người chung với U. |
| `gra_has_group` | Bằng 1 khi có ít nhất một nhà hàng như vậy. |
| `gra_density_30d` | Số cạnh thực tế chia số cạnh tối đa giữa U và tập gồm nhà hàng đang xét cùng các nhà hàng có ít nhất hai người chung. |

Nếu không có cụm, mật độ bằng 0. Nếu không có người chung, cả hai giá trị
cực đại bằng 0. Cờ cụm mô tả nhà hàng trong tuần, không xác nhận từng người
trong U tham gia nhóm. Ngưỡng hai người là quy ước ban đầu để loại trường hợp
chỉ một người ghé nhiều nơi. Bộ phát triển thiếu lịch sử ngoài 80 nhà hàng,
nên chỉ dùng để kiểm tra mã.

## Tạo và kiểm tra

```bash
python -m pytest -q tests/test_graph_features.py tests/test_data_split.py
python scripts/make_graph_features.py
python scripts/make_graph_features.py --dataset yelpnyc
```

Script mặc định chạy trên `yelpnyc_dev`.
Mỗi bộ lưu `feat_graph.parquet` trong thư mục tương ứng dưới `data/interim/`.
Không cần nhãn để tạo bảng. Việc so sánh khả năng tìm lại nhóm giả lập với P3
cần bảng nhóm trên cùng dữ liệu đã bơm và cùng mốc tuần.


## Tìm lại nhóm giả lập trên Validation

```bash
python scripts/evaluate_group_recovery.py --dataset yelpnyc
python -m pytest -q tests/test_graph_recovery.py tests/test_synthetic_injection.py
```

Cấu hình nằm trong [synthetic.yaml](../configs/synthetic.yaml). Có thể chạy thử với
`--dataset yelpnyc_dev`. Đường dẫn kết quả mặc định là `outputs/graph_recovery/<bộ>/`.
Script chỉ bơm vào bản sao trong bộ nhớ. Mỗi seed có bốn bảng Parquet mô tả nhóm
giả lập, thành viên, nhà hàng và review. Bộ sinh dùng lịch sử Train để chọn người
và nhà hàng, đồng thời loại cặp người–nhà hàng đã có trong Train hoặc Validation
để tránh tạo bản ghi trùng. Phép loại trùng thuộc khâu thiết kế thí nghiệm.
Bộ sinh sắp người dùng theo `user_id` trước khi lấy mẫu và dùng `product_id`
để phá hòa khi nhiều nhà hàng cùng điểm trung bình. Cách này giữ nguyên
nhóm được bơm khi đổi thứ tự dòng hoặc đánh lại `review_id` với cùng seed.
Bộ phát hiện chỉ nhận mã review, mã người dùng, mã nhà hàng, ngày và số sao
trong cửa sổ hiện tại. Mã review chỉ dùng để nối kết quả và đếm độ phủ.
Khi chấm, mỗi nhóm khớp phải có ít nhất một review bơm của chính chiến dịch
trong cửa sổ của cảnh báo. Chỉ tính một nhà hàng là tìm lại được nếu tại đó
có review bơm của chiến dịch trong các review dùng làm bằng chứng.

Cờ `recurring` đánh dấu cụm đã qua lọc theo sao và mật độ, có ít nhất hai
thành viên đánh giá các nhà hàng trong cụm ở cả tuần hiện tại lẫn phần trước
của cửa sổ 30 ngày. Cờ này giúp ưu tiên xem xét và không loại cảnh báo khác.

| File | Nội dung |
|---|---|
| `tau_curve.csv`, `selection.json` | Quét ngưỡng và chọn ngưỡng trên các seed hiệu chỉnh |
| `by_seed.csv`, `summary.csv` | Chỉ số từng seed và trung bình theo kịch bản, phương pháp |
| `by_group.csv` | Kết quả ghép từng nhóm, số nhà hàng trùng và tuần của phiên bản được giữ |
| `coverage.csv` | Độ phủ review trên Validation gốc |
| `restaurant_alerts.csv` | Nhà hàng theo tuần, quy mô nhóm, mật độ và cờ `recurring` trên Validation gốc |
| `priority_by_seed.csv` | So sánh toàn bộ cảnh báo với nhóm ưu tiên trên các seed riêng, gồm cả đối chứng toàn 5 sao |

Các biến thể ở bước 4 phục vụ phân tích riêng. Chúng không ghi thêm cột vào
`feat_graph.parquet`. Đọc [báo cáo tìm lại nhóm](../reports/restaurant_group_recovery.md)
để xem quy tắc phát hiện, các lần điều chỉnh và giới hạn của thí nghiệm.
