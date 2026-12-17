"""Render TV4 stage 3 results after the three runs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parents[1] / 'reports/hien_stage3'
scores = pd.read_csv(out/'ablation.csv').set_index('model')
expected = {'B1', 'B3'} | {f'{mode}_{block}' for mode in ('only', 'without')
                           for block in ('pair', 'group', 'text', 'time')}
if set(scores.index) != expected or not scores.index.is_unique:
    raise ValueError('Missing or duplicated ablation case')
if not scores[['AP', 'AUC']].apply(lambda col: col.between(0, 1).all()).all():
    raise ValueError('Invalid validation metric')
if not ((scores.train == 47249) & (scores.validation == 10058)).all():
    raise ValueError('Unexpected YelpZip split')
paths = [out/f'profile_{f}.csv' for f in (.1,.3,1.)]
paths.extend(sorted(out.glob('profile_yelp*_1.0.csv')))
profile = pd.concat([
    pd.read_csv(path).assign(dataset=path.stem.removeprefix('profile_').rsplit('_', 1)[0]
                             if path.name.startswith('profile_yelp') else 'yelpzip')
    for path in paths
]).sort_values('rows')
profile = profile[~profile.stage.str.startswith('train_') | (profile.stage == 'train_B3')]
fig, axes = plt.subplots(1,2,figsize=(12,5),layout='constrained')
for stage, points in profile.groupby('stage'):
    for ax, col in zip(axes,['seconds','peak_rss_mib']):
        ax.plot(points.rows,points[col],marker='o',label=stage)
for ax, title in zip(axes,['Runtime (s, log scale)','Peak process-tree RSS (MiB)']):
    ax.set(xlabel='YelpZip reviews',ylabel=title)
axes[0].set_yscale('log')
axes[1].legend(fontsize=8)
fig.savefig(out/'scalability.png',dpi=150)
plt.close(fig)
delta = scores.AP - scores.loc['B3','AP']
fig, ax = plt.subplots(figsize=(9,5),layout='constrained')
ax.barh(delta.index,delta)
ax.axvline(0,color='black',lw=.7)
ax.set_xlabel('Validation AP minus full B3 AP')
fig.savefig(out/'ablation.png',dpi=150)
plt.close(fig)
blends = pd.read_csv(out/'blend_validation.csv').set_index('candidate')
blend = blends.loc['B1_B3_equal_weight']
blocks = blends.loc['four_block_equal_weight']
report = f"""# Hiền — Giai đoạn 3 trên YelpZip

Dùng cùng {int(scores.iloc[0].train):,} review Train và {int(scores.iloc[0].validation):,} review Validation cho mọi cấu hình. Test được loại bằng ranh giới thời gian trước khi đọc nội dung và nhãn. Dùng split do TV5 tạo trong giai đoạn 2. LightGBM và đặc trưng B1 dùng cấu hình TV5, TF-IDF chỉ fit Train.

B3 đạt AP {scores.loc['B3','AP']:.5f}, ROC-AUC {scores.loc['B3','AUC']:.5f}. B1 đạt AP {scores.loc['B1','AP']:.5f}. Đây là kết quả trên một split theo thời gian.

Thử lấy trung bình xác suất của B1 và B3 với trọng số bằng nhau. Ứng viên này đạt AP {blend.AP:.5f}, chênh {blend.AP - scores.loc['B1','AP']:+.5f} so với B1. Kết quả B3 thuần được giữ riêng trong bảng.

Một thử nghiệm tiếp theo dùng bốn mô hình `only_*`, mỗi mô hình nhận B1 và một khối đặc trưng. Trung bình bốn xác suất với trọng số 25% mỗi mô hình đạt AP {blocks.AP:.5f} (ΔAP {blocks.AP - scores.loc['B1','AP']:+.5f} so với B1), ROC-AUC {blocks.AUC:.5f}. Ứng viên này được thử sau khi xem ablation trên cùng tập Validation. Nó cần huấn luyện và chấm cả bốn mô hình.

| Cấu hình | Số cột | AP | ROC-AUC | ΔAP so với B3 |
|---|---:|---:|---:|---:|
"""
for name,row in scores.iterrows():
    report += f"| {name} | {int(row['columns'])} | {row.AP:.5f} | {row.AUC:.5f} | {delta[name]:+.5f} |\n"
report += """
B1 là nền chung. only_X thêm riêng khối X vào B1; without_X bỏ khối X khỏi B3. pair là đồng đánh giá, group là các cột cấu trúc fpg_, text là GCS, time là toàn bộ tmp_ (burst, GTW/GD/GETF và cờ bằng chứng). Đây là ablation các cột đầu vào mô hình. Khi bỏ cột cấu trúc nhóm, vẫn cần khai phá ứng viên để tính GCS và thời gian nhóm.

![Ablation](ablation.png)

## Đo khả năng mở rộng

Ba tiến trình Python mới chạy tuần tự trên các tiền tố thời gian 10%, 30%, 100% của Train+Validation, lấy trọn tuần cuối. Mỗi lần đều tạo lại nhóm theo từng tuần bằng bộ khai phá tập đóng TV2. Số review ghi ở bảng là số đầu vào của pipeline. Bước train_B3 ở hai tiền tố nhỏ huấn luyện trên toàn tiền tố; lần đầy đủ chỉ huấn luyện trên Train. Đo thời gian thực và lấy mẫu tổng RSS của Python cùng các tiến trình con (bao gồm Node) mỗi 100 ms. RAM là đỉnh quan sát của cả tiến trình trong bước, gồm dữ liệu đã nạp từ các bước trước; có thể bỏ sót đỉnh ngắn. Cache hệ điều hành không được xóa. Một lần đo mỗi kích thước.

| Lát | Review đã xử lý | Bước | Giây | Peak RSS (MiB) |
|---|---:|---|---:|---:|
"""
for row in profile.itertuples():
    report += f"| {row.dataset} | {row.rows} | {row.stage} | {row.seconds:.2f} | {row.peak_rss_mib:.1f} |\n"
report += """
![Scalability](scalability.png)

GCS dùng `compute_official_gcs_features` của TV3 trên main 75086df. Thời gian group_and_GCS gồm cả gộp đặc trưng nhóm. Ba tiền tố của bộ 67k được đo riêng. Các lát lớn của TV1 chỉ xuất hiện trên biểu đồ sau khi có số đo trực tiếp.

Lần đo các tiền tố 67k có chạy đồng thời sweep TV2 nên thời gian có thể chịu ảnh hưởng do chia sẻ CPU. Khi có các file Parquet của TV1, chạy từng lát bằng `python scripts/hien_stage3.py --dataset <tên_lát>` rồi dựng lại báo cáo. Bước đo dùng phần Train+Validation của từng lát, với ranh giới tuần của TV5.

Tái lập từ thư mục gốc sau khi ingest và chạy phần Hiền giai đoạn 2:

```powershell
foreach ($f in @('0.1','0.3','1')) { .venv/Scripts/python.exe scripts/hien_stage3.py --fraction $f }
.venv/Scripts/python.exe scripts/hien_stage3_report.py
```
"""
(out/'README.md').write_text(report,encoding='utf8')
