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
Không cần nhãn để tạo bảng. Để so với P3, script đánh giá chạy lại cấu hình nhóm
chính thức của P3 trên cùng dữ liệu đã bơm và cùng mốc tuần (`p3_official`).


## Tìm lại nhóm giả lập trên Validation

```bash
python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3   # khoảng 5 phút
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

Các bảng CSV, trừ `by_group.csv`, được chép tay vào `results/` với tiền tố `graph_recovery_`.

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

## Xếp hạng nhóm bằng đồ thị ngẫu nhiên

```bash
python scripts/rank_restaurant_groups.py --dataset yelpnyc --workers 2
python -m pytest -q tests/test_graph_ranking.py
```

Script dùng dữ liệu Train và Validation, tự tạo lại các nhóm ứng viên theo tuần.
Mặc định dùng một tiến trình và bộ phát triển. Cấu hình nằm trong mục `ranking`
của [synthetic.yaml](../configs/synthetic.yaml). Chạy trên YelpNYC để tái lập
[báo cáo xếp hạng](../reports/restaurant_group_ranking.md).

Với mỗi cụm đã qua lọc theo sao và mật độ, lấy đồ thị đơn gồm tất cả cạnh
người–nhà hàng trong 30 ngày kết thúc vào Chủ nhật. Các đại lượng được
tính trước khi đối chiếu với bảng bơm.

| Cột | Cách tính |
|---|---|
| `popularity` | Trung bình cosine trên từng cặp nhà hàng trong cụm. Với tập người đánh giá A và B, chia số người chung cho căn bậc hai của tích hai kích thước tập. |
| `edges_observed` | Số cạnh thực tế nối người trong cụm tới nhà hàng trong cụm. |
| `edges_expected` | Tích tổng bậc hai phía của cụm chia cho số cạnh toàn cửa sổ. |
| `null_score` | Âm log cơ số 10 của xác suất mô hình ngẫu nhiên sinh ít nhất số cạnh quan sát được cho hai tập đỉnh cố định. |
| `focus` | Tỷ lệ cạnh của thành viên đi tới các nhà hàng trong cụm. |
| `agreement` | Tỷ lệ cao hơn giữa hai nhóm review 1–2 sao và 4–5 sao trên tổng số review nội cụm. |
| `returning_share` | Tỷ lệ thành viên viết review trong cụm ở cả tuần đang xét và phần trước của cửa sổ. |
| `combined` | `null_score × focus × agreement × (1 + returning_share) / 2`. |

Mô hình cấu hình hai phía ghép ngẫu nhiên các đầu cạnh của người dùng với
các đầu cạnh của nhà hàng. Với M cạnh toàn cửa sổ, U đầu cạnh của nhóm người
và P đầu cạnh thuộc nhóm nhà hàng, số cạnh nội cụm tuân theo phân phối
siêu bội Hypergeom(M, P, U). Mô hình bảo toàn bậc hai phía và cho phép cạnh
song song khi ghép ngẫu nhiên. Đồ thị quan sát đã gộp cạnh lặp. Cụm được
khai phá từ chính dữ liệu nên xác suất đuôi chỉ dùng để xếp hạng.

Kết quả nằm trong `outputs/graph_ranking/<bộ>/`. File `weekly_scores.csv` giữ
mọi cụm trên Validation gốc, xếp theo điểm kết hợp trong từng tuần. Các cột
`pass_*` đánh dấu cụm đạt từng ngưỡng. Script không thay đổi `feat_graph.parquet`.
`development.csv` và `selection.json` lưu lưới điểm và ngưỡng đã chọn trước khi
chấm 20 seed mới. `by_seed.csv`, `summary.csv` và `intervals.csv` lưu kết quả
từng seed, số liệu gộp và khoảng bootstrap cho chênh lệch so với cách giữ toàn bộ ứng viên.
