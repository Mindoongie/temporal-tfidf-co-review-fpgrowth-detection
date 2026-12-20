# Rà soát phản biện dự án phát hiện review giả

Phạm vi: toàn bộ thư mục `D:\Detecting-Review-Manipulation-on-E-Commerce-Platforms` (mã nguồn, config, docs, reports, outputs, git log), `chốt.md`, báo cáo chất lượng dữ liệu. Chỉ đọc, không sửa file. Ngày rà soát: 20/12/2026.

## Tóm tắt một đoạn

Dự án thực chất đang làm: **huấn luyện mô hình bắt chước bộ lọc review của Yelp** (nhãn filtered/recommended) trên một tập con 67k review được cắt từ một bản sao YelpZip tải trên mạng, rồi thử xem việc thêm đặc trưng “nhóm cấu kết” (đồng đánh giá theo cặp, FP-Growth/LCM, tương đồng văn bản nhóm, chỉ số thời gian nhóm) có làm mô hình tốt hơn không. **Kết quả chính của nhóm đã trả lời câu hỏi đó: không.** B2 và B3 không vượt B1 (AP 0,341 → 0,341 → 0,336), nhóm FP-Growth chỉ phủ khoảng 1% review, và trên dữ liệu bơm giả lập thì B1–B3 gần như mù (AP ≈ 0,012). Kỹ thuật chống rò rỉ được làm rất kỹ, nhưng câu hỏi nghiên cứu, cách chọn dữ liệu và cách chia việc mới là chỗ hỏng.

## 1. Dự án đang làm gì, bài toán có rõ không

- Tiêu đề README dài 25 từ, liệt kê kỹ thuật (Temporal Splits, TF-IDF, Pairwise Co-Review, FP-Growth) thay vì nêu câu hỏi. Đó là dấu hiệu dự án được định nghĩa theo **danh sách kỹ thuật cần có cho đủ 5 người**, không theo một câu hỏi.
- Có ít nhất ba bài toán bị trộn vào nhau: (a) phân loại từng review là bị lọc hay không (có giám sát, nhãn Yelp); (b) tìm nhóm cấu kết (không giám sát, không có nhãn nhóm thật); (c) đo khả năng mở rộng. Mỗi cái cần dữ liệu, metric và kết luận khác nhau, nhưng đang bị buộc chung vào thang B0 → B1 → B2 → B3.
- Giả thuyết ngầm là “thêm đặc trưng nhóm sẽ cải thiện phát hiện”. Giả thuyết này chưa bao giờ được viết ra rõ ràng, và dữ liệu hiện có đã bác bỏ nó (mục 3.1).
- Tên repo nói “E-Commerce Platforms” và README nói “Large-Scale”, nhưng dữ liệu là 200 nhà hàng Yelp, 67k review. Cả hai từ đều không đúng.

## 2. Dữ liệu: nguồn gốc và độ tin cậy

### 2.1 Dữ liệu đang dùng thực sự là gì

- YelpChi **chưa bao giờ có** (docs/data.md ghi rõ: phải email xin tác giả Shebuti Rayana, chưa xin được).
- Thay vào đó nhóm dùng một file `Yelp_Dataset.zip` tải từ nguồn không ghi rõ, chứa `yelpzip.csv` (cột `unnamed: 0, user_id, prod_id, rating, label, date, text, tag`), `Yelp dataset.xlsx`, `Yelp Metadata.xlsx`. Đây **không phải định dạng phát hành gốc** của Rayana & Akoglu (bản gốc là file `metadata` + `reviewContent` dạng TSV). Cột `unnamed: 0` và `tag fake/real` cho thấy đây là bản đã qua tay một người khác (kiểu Kaggle/GitHub). **Repo không ghi URL, tác giả upload, ngày tải hay checksum của file zip này.**
- Bộ chính `yelpzip` (67.413 review) **do nhóm tự cắt** bằng `scripts/make_sub_from_zip.py`, với `TARGET = 67395` chính là cỡ của YelpChi. Tức là nhóm tạo ra một bộ “cỡ YelpChi” để thế chỗ YelpChi, nhưng nó không phải YelpChi (không phải Chicago, không có khách sạn; dòng đầu tiên là quán cheesesteak ở Philadelphia).

### 2.2 Có phải dữ liệu giả không

Khả năng cao **không phải dữ liệu bịa**, nhưng là **bản phân phối lại không chính thức, chưa được xác minh**:

- `yelpzip.csv` có 608.458 review, rất sát con số chính thức của YelpZip (608.598). Lát `yelpnyc` có tỷ lệ bị lọc 10,27%, khớp đúng con số chính thức của YelpNYC (359.052 review, 10,27%). Các dấu hiệu này cho thấy file là bản sao (có thể đã bị rơi \~140 dòng) của dữ liệu thật.
- Nhưng: thiếu 140 dòng chưa được giải thích; không có checksum; giấy phép của bộ gốc là cấp theo yêu cầu cho mục đích học thuật, dùng bản tải lại mà không trích dẫn và ghi chú là vi phạm tinh thần đó. Báo cáo phải ghi rõ “bản YelpZip phân phối lại từ \[nguồn\], đã đối chiếu thống kê với ODDS”, không được gọi là YelpChi.

### 2.3 Lỗi nghiêm trọng: tập con bị chọn có thiên lệch

`make_sub_from_zip.py` chọn nhà hàng bằng **thuật toán tham lam ưu tiên nhà hàng có nhiều reviewer trùng với các nhà hàng đã chọn** (`score += M[new].sum(axis=0)`). Tức là bộ 67k được cố ý dựng để **dày đặc quan hệ đồng đánh giá**, đúng thứ mà B2/B3 khai thác. Đây là thiên lệch chọn mẫu: mọi kết quả về coverage, số nhóm, đồng đánh giá đều bị thổi phồng so với dữ liệu tự nhiên, và không được nêu ở đâu trong docs. Thêm nữa, bộ 67k được loại hết user và nhà hàng dính NYC, nên nó cũng không đại diện cho YelpZip.

### 2.4 Nhãn có đáng tin không

- Nhãn là **quyết định của bộ lọc Yelp tại thời điểm crawl**, không phải sự thật “giả/thật”. Mukherjee et al. (2013) đã chỉ ra bộ lọc này dựa nặng vào hành vi tài khoản (ít review, tài khoản mới). Vì vậy mô hình có giám sát ở đây chủ yếu học lại luật của Yelp, không phải phát hiện thao túng.
- Nhãn được gán **sau khi** Yelp đã thấy toàn bộ lịch sử tương lai của user. Nhóm làm đặc trưng nhân quả rất cẩn thận, nhưng chính nhãn đã chứa thông tin tương lai. Điều này không làm sai kết quả, nhưng làm cho phần “chống rò rỉ” bị trình bày quá mức so với ý nghĩa thực.
- 82,8% user có dưới 3 review và viết 48% số review. Với nhóm này, không có bằng chứng nhóm nào khả dĩ, nên bài toán “phát hiện cấu kết” chỉ áp dụng được cho phần nhỏ dữ liệu ngay từ đầu.

## 3. Lỗ hổng phương pháp và đánh giá (xếp theo mức nghiêm trọng)

### 3.1 \[Rất nghiêm trọng\] Đóng góp chính không có tác dụng, nhưng dự án vẫn chạy tiếp như thể có

`outputs/pipeline/yelpzip/comparison_val.csv` (LightGBM, Validation):

| Mức | AUC | AP | P@100 |
| --- | --- | --- | --- |
| B0 | 0,655 | 0,217 | 0,33 |
| B1 | 0,771 | 0,342 | 0,60 |
| B2 (+ cặp) | 0,769 | 0,341 | 0,60 |
| B3 (+ nhóm) | 0,768 | 0,336 | 0,51 |

B3 còn kém B1. Coverage nhóm là 1,09% review (`run_summary.json`), cấu hình tốt nhất trong lần quét chỉ đạt 4,28%. Ablation của TV4 (`reports/hien_stage3/ablation.csv`) cho mọi biến thể nằm trong khoảng AP 0,329–0,342, chênh nhau 0,01 trên **một lần chia, một seed, không khoảng tin cậy**: đây là nhiễu, không thể rút ra kết luận về trụ cột nào. Bộ phận lớn nhất của dự án (TV2, TV3 phần nhóm, TV4 phần nhóm) đang tối ưu cho một tín hiệu đã chứng minh là gần như bằng 0.

### 3.2 \[Rất nghiêm trọng\] Đánh giá giả lập là vòng tròn và quá nhỏ

- Chỉ bơm 8 nhóm cấu kết + 2 nhóm đối chứng (326 review). Mọi tỷ lệ như “Candidate Recall 8/8” có sai số khổng lồ.
- Nhóm giả lập do chính nhóm thiết kế theo đúng giả định của phương pháp, nên kết quả tốt (nếu có) cũng không chứng minh được gì về thao túng thật.
- τ được chọn là 0,25 (rất lỏng) theo tiêu chí bắt buộc Candidate Recall ≥ 0,5, trên chính 8 nhóm dùng để báo cáo. Ở τ = 0,5, recall rơi xuống 0,375.
- Candidate precision 3% (8/258), 2/2 nhóm đối chứng hợp lệ đều bị gắn cờ, Top-10 và Top-20 recovery bằng 0. Review-level B1–B3 trên synthetic có AP ≈ 0,012. Tóm lại: **phương pháp không phân biệt được cấu kết với đợt tăng hợp lệ**, và chính báo cáo TV5 đã ghi điều này.

### 3.3 \[Nghiêm trọng\] Metric và mất cân bằng

- Tỷ lệ dương 15%, dùng `class_weight=balanced` rồi báo F1 ở ngưỡng cố định 0,5 (precision 0,23, recall 0,83). Con số F1 này gần như vô nghĩa; chỉ nên báo AP (đã chọn làm metric chính, tốt) và F1/P@K ở ngưỡng chốt trên Validation.
- Precision@100 trên \~10k review dao động rất mạnh; không nên dùng để xếp hạng biến thể khi không có CI.
- Không có baseline “ngây thơ” kiểu chỉ dùng số review của user và tuổi tài khoản. Theo hiểu biết về bộ lọc Yelp, baseline này có thể đạt gần B1; nếu đúng thì 500 cột TF-IDF cũng chỉ là trang trí.

### 3.4 \[Trung bình\] Rò rỉ dữ liệu: làm tốt nhưng chưa đủ chỗ cần

Điểm tốt: chia theo thời gian, TF-IDF fit trên Train, đặc trưng nhân quả theo snapshot tuần, kiểm bất biến tương lai tự động (`src/drm/leakcheck.py`), không dùng cột hồ sơ user lúc crawl. Đây là phần chất lượng nhất của dự án.

Chỗ còn hở:

- Cùng user xuất hiện ở Train và Val/Test. Với nhãn phụ thuộc mạnh vào user, mô hình có thể nhớ user. Nên báo thêm kết quả tách theo user mới/cũ.
- Chọn tập con (mục 2.3) và tinh chỉnh tham số khai phá đều dùng thông tin của toàn bộ dữ liệu, kể cả giai đoạn Test.
- Kiểm rò rỉ chạy mất 249 giây trong tổng 484 giây pipeline: tốn hơn cả phần khai phá.

### 3.5 \[Trung bình\] Chỉ một lần chia, một tập, không kiểm định thống kê

Mọi so sánh B0–B3 dựa trên một ranh giới thời gian duy nhất. Cần ít nhất rolling-origin (3–5 mốc) hoặc bootstrap CI cho AP trước khi nói B nào hơn B nào.

## 4. Chia việc cho 5 người

### 4.1 Hiện trạng

`chốt.md` chia **theo kỹ thuật** (dữ liệu, FP-Growth, văn bản, thời gian, benchmark) nhưng mọi kỹ thuật đều phải đổ về **một mô hình B3 duy nhất**. Hệ quả:

- Không ai sở hữu trọn một kết quả. Mỗi con số trong bảng B3 phụ thuộc cả 5 người; một người trễ là cả nhóm kẹt.
- TV1 thành người gác cổng tích hợp: viết pipeline, kiểm rò rỉ, cache, provenance, protocol audit, lát dữ liệu. Phần lớn công sức TV1 là làm khung cho người khác, không phải khai phá dữ liệu.
- Chồng chéo rõ: quy ước mốc thời gian được định nghĩa lại ở TV1 (`drm/snapshot.py`), TV5 (`temporal_split.py`), TV3 (`--train-cutoff`), TV4 (`temporal.mjs`), đến mức phải có thêm `protocol_audit.py` chỉ để kiểm tra 4 bản có khớp nhau không. Khai phá nhóm có bản TV2 (`rmd/tv2/mining.py`) và bản tham chiếu FP-Max của TV1. Đặc trưng thời gian cá nhân có cả ở TV4 (Node) và TV5 (`b1_features.py`).
- Ablation (TV4) và benchmark (TV5) cùng huấn luyện B0–B3, hai nơi khác nhau.
- Git log: 45 commit, 6 tên tác giả cho 5 người, nhánh lạ `origin/origin/cuc`; phần lớn commit là “merge GĐx”, tức làm theo đợt rồi dồn lại.

### 4.2 Đề xuất: chia theo câu hỏi, mỗi người một kết quả độc lập

Giữ một tầng dùng chung thật mỏng (1 file schema, 1 file split, 1 loader, chốt trong tuần đầu rồi khóa), sau đó mỗi người sở hữu một câu hỏi có số liệu và kết luận riêng, không cần chờ người khác:

| Người | Câu hỏi riêng | Đầu ra độc lập |
| --- | --- | --- |
| A | Bộ lọc Yelp dựa vào gì? Baseline hành vi đơn giản đạt bao nhiêu? | Bảng baseline + phân tích đặc trưng quan trọng, tách user mới/cũ |
| B | Văn bản có thêm thông tin ngoài hành vi không? | TF-IDF/n-gram, phân tích lỗi ngôn ngữ, so với baseline của A |
| C | Khai phá tập phổ biến tìm ra nhóm gì trên dữ liệu thật? | FP-Growth/LCM, coverage, mô tả và trực quan hóa nhóm, tỷ lệ bị lọc trong nhóm so với ngoài nhóm (không cần mô hình) |
| D | Có phát hiện được đợt tăng bất thường theo thời gian không? | Burst detection theo sản phẩm, đối chiếu tỷ lệ bị lọc trong burst |
| E | Phương pháp nhóm có bắt được cấu kết giả lập không, và có báo nhầm đợt tăng hợp lệ không? | Bộ giả lập đủ lớn (ví dụ ≥ 100 nhóm, nhiều seed), chọn τ trên một seed, báo trên seed khác |

Tích hợp chỉ là một bước cuối: ghép đặc trưng của B, C, D vào mô hình của A để trả lời “có cải thiện không”. Bước này không chặn phần nào khác.

## 5. Tổ chức mã nguồn và tài liệu

- **Hai ngôn ngữ** (Python + Node.js cho riêng TV4) chỉ vì một người quen Node. Phải có `temporal_bridge.py` gọi Node từ Python. Nên chuyển hết về Python.
- **Năm không gian tên** trong `src/`: `drm/`, `rmd/tv2/`, `text_pipeline/`, `features/`, `models/`, cộng file rời ở gốc (`data_loader.py`, `metrics.py`, `synthetic_injection.py`, `temporal_split.py`) và `.mjs`. Hai package tên gần giống nhau (`drm`, `rmd`).
- **Hai thư mục cấu hình** `config/` và `configs/`, trộn YAML và JSON (6+ file), phải có code kiểm tra chéo seed và tỷ lệ chia giữa chúng.
- **Tài liệu đặt theo tên người và giai đoạn** (`lanh_giai_doan_1.md`, `hien_giai_doan_2.md`, `tv5_giai_doan_3.md`) thay vì theo chủ đề. README thực chất là nhật ký công việc từng người, không cho người đọc biết dự án kết luận gì.
- **Kết quả chính nằm trong `outputs/`, bị gitignore**: bảng B0–B3 và kết quả synthetic không nằm trong repo, chỉ có ở máy người chạy.
- File sinh tự động bị commit: `reports/yelpzip_text_stage1/tfidf/*.parquet`, `*.joblib` (\~6 MB). Thư mục `.github/modernize/` chứa hook telemetry của công cụ IDE, không liên quan dự án.
- Hiện đang có thay đổi chưa commit ở `README.md`, `src/drm/stages/groups.py` và thư mục `data/mock/` chưa theo dõi, trên nhánh `thaoanh`.

Đề xuất cấu trúc: một package `src/reviewmining/` với `data/`, `features/`, `mining/`, `models/`, `eval/`; một `configs/` duy nhất; `docs/` theo chủ đề (`data.md`, `method.md`, `results.md`, `limitations.md`); `results/` nhỏ được commit chứa bảng số liệu cuối.

## 6. Hướng đi lại đề xuất

1. **Viết lại câu hỏi nghiên cứu trong 2 câu.** Gợi ý trung thực với dữ liệu: “Bộ lọc Yelp có thể được tái tạo bằng đặc trưng nào, và đặc trưng nhóm cấu kết (FP-Growth, đồng đánh giá) có thêm thông tin gì không?”. Kết quả âm tính hiện có là một phát hiện hợp lệ, nên trình bày thẳng thay vì cố tối ưu tiếp.
2. **Sửa dữ liệu:** ghi rõ nguồn file zip và checksum; đổi tên bộ thành “YelpZip (bản phân phối lại), tập con 200 nhà hàng”; bỏ cách chọn tham lam theo đồng đánh giá, thay bằng chọn ngẫu nhiên nhà hàng (hoặc báo song song hai cách để đo thiên lệch). Vẫn nên email lại tác giả xin YelpChi/YelpZip gốc.
3. **Thêm baseline hành vi tối giản** (số review của user, tuổi tài khoản, độ lệch sao). Mọi đóng góp khác phải vượt nó.
4. **Đánh giá có sai số:** rolling-origin nhiều mốc hoặc bootstrap CI; bỏ F1 ở ngưỡng 0,5.
5. **Giả lập:** tăng số nhóm lên hàng trăm, nhiều seed, chọn τ trên seed riêng; báo rõ tỷ lệ báo nhầm đợt tăng hợp lệ.
6. **Phân tích nhóm nên đứng riêng** như một bài khai phá mô tả (nhóm tìm được là gì, tỷ lệ bị lọc bên trong ra sao), không ép thành đặc trưng cho mô hình phân loại.
7. **Chia lại việc theo câu hỏi** như bảng 4.2, gộp mã về một package Python, một thư mục config, tài liệu theo chủ đề.

## Nguồn đã kiểm tra

- Trong repo: `README.md`, `chốt.md`, `docs/data.md`, `scripts/make_sub_from_zip.py`, `reports/data_quality_yelpzip.md`, `reports/data_quality_yelpnyc.md`, `reports/tv1_stage3_slices.md`, `outputs/pipeline/yelpzip/comparison_val.csv`, `outputs/pipeline/yelpzip/run_summary.json`, `reports/hien_stage3/ablation.csv`, `reports/tv2_stage3_yelpzip.md`, `reports/tv5_giai_doan_3_yelpzip.md`, `src/features/b1_features.py`, `config/config_yelpzip.yaml`, `.gitignore`, git log.
- Trang chính thức của bộ dữ liệu: [YelpChi](https://odds.cs.stonybrook.edu/?p=565), [YelpNYC](https://odds.cs.stonybrook.edu/?p=552), [YelpZip](https://odds.cs.stonybrook.edu/?p=562).
