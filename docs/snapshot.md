# Quy tắc snapshot chống rò rỉ

**Thời điểm ra quyết định**: hệ thống chấm điểm theo lô vào cuối mỗi kỳ (mặc định **cuối tuần, Chủ nhật**;
đặt `snapshot.freq: M` để chấm cuối tháng).

Với các mốc `t_1 < t_2 < …`:

1. **Tập đã quan sát** tại `t_k` gồm mọi review có `timestamp <= t_k`. Không module nào được đọc review có `timestamp > t_k`.
2. **Lô chấm điểm** của `t_k` gồm review có `t_{k-1} < timestamp <= t_k`. Mỗi review được chấm **đúng một lần**,
   ở mốc đầu tiên sau khi xuất hiện. Kỳ không có review được gộp vào kỳ sau.
3. Đặc trưng của review trong lô `t_k` (cá nhân, sản phẩm, cặp, nhóm, burst...) chỉ tính từ tập đã quan sát tại `t_k`.
   Ví dụ "số review của user" là số review của user có `timestamp <= t_k`, *không phải* trên toàn bộ dữ liệu.
4. Yelp chỉ có **ngày**, nên các review cùng lô có thể thấy nhau. Điều này hợp lệ, vì quyết định đưa ra lúc cuối kỳ khi cả lô đã tồn tại.
5. **Nhãn không lộ cho module đặc trưng**: `snap.observed` và `snap.batch` đã bỏ `label`, `label_raw`.
   Dùng nhãn để huấn luyện là việc của giao thức Train/Val/Test (`temporal_split.py`): mô hình huấn luyện ở mốc nào
   chỉ dùng nhãn của review đã quan sát tại mốc đó.
6. Mọi thứ *fit* trên dữ liệu (TF-IDF, scaler, ngưỡng...) chỉ fit trên phần Train theo `temporal_split.py`.

## API (`src/data/snapshot.py`)

| Hàm | Dùng để |
|---|---|
| `build_snapshots(reviews, freq)` | bảng các mốc cắt (schema `snapshots`) |
| `iter_snapshots(reviews, freq)` | duyệt `Snapshot(snapshot_id, cutoff, prev_cutoff, observed, batch)` |
| `compute_by_snapshot(reviews, fn, freq)` | chạy `fn(snap)` ở từng mốc, ghép kết quả và **tự kiểm rò rỉ** |
| `observed_view / batch_view(reviews, cutoff, ...)` | lấy view tại một mốc tùy ý |

`compute_by_snapshot` báo `LeakageError` khi: có cột nhãn; có review được chấm ở mốc *trước* khi nó xuất hiện;
review bị chấm ở mốc muộn hơn lô của nó; hoặc một review bị chấm nhiều lần. Kết quả có khóa `review_id`, lưu bằng
`src.data.dataset.save_features`.

**Hiệu năng**: tính lại từ đầu ở mỗi mốc tuần tốn O(n × số mốc). Với YelpNYC (~354k review) nên tính tăng dần (cộng dồn thống kê theo lô), nhưng hàm đặc trưng vẫn phải qua `check_future_invariance`.
Kiểm rò rỉ cho bảng đặc trưng bất kỳ: `src/data/leakcheck.py`.

## Test bắt buộc cho hàm đặc trưng mới

Mốc cắt phải là Chủ nhật. Cắt giữa tuần sẽ báo lỗi oan.

```python
import pandas as pd
from src.data.leakcheck import check_future_invariance, check_label_invariance, check_order_invariance
from src.data.mock import make_mock

def test_my_features_no_leak():
    r = make_mock(seed=1)["reviews"]
    sundays = pd.date_range(r["timestamp"].min(), r["timestamp"].max(), freq="W-SUN")
    check_future_invariance(my_features, r, [sundays[len(sundays) // 2], sundays[-5]])
    check_label_invariance(my_features, r)
    check_order_invariance(my_features, r)      # review_id chứa nhãn, xem data.md
```

Thứ cần fit (TF-IDF, Isolation Forest...) thì fit trước trên Train rồi truyền vào hàm, không fit bên trong.
