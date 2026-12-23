# Slide Thuyết trình: Khai phá bài đánh giá bị bộ lọc Yelp ẩn

> **Nguồn:** [overleaf_report.pdf](overleaf_report.pdf) · **Hình ảnh:** [reports/figures/](reports/figures/)

---

## Slide 1: Trang bìa

![Logo UET - Viện Trí tuệ Nhân tạo](reports/figures/uet_ai_logo.png)

# Khai phá bài đánh giá bị bộ lọc Yelp ẩn trên dữ liệu YelpNYC và YelpZip

*Phân tích từ năm góc khai phá: Hành vi, Văn bản, Luật kết hợp và tập phổ biến, Bất thường theo thời gian và Quan hệ người dùng – nhà hàng*

- **Đơn vị:** ĐHQGHN — Trường ĐH Công nghệ — Viện Trí tuệ Nhân tạo
- **Học phần:** Khai phá dữ liệu · Hà Nội, 12/2026
- **Nhóm thực hiện:** Nguyễn Thị Lan Anh (24022256) · Lê Hoàng Thảo Anh · Lê Hồng Phương Chi · Nguyễn Thị Thu Cúc · Nguyễn Thị Hiền · Vũ Hoàng Diệu Linh

---

## Slide 2: Bài toán & Cách hiểu đúng nhãn

- **Hướng tiếp cận:** Khảo sát bài bị bộ lọc Yelp ẩn từ 5 góc khai phá độc lập, sau đó kiểm chứng xem ghép lại có tốt hơn mô hình nền hành vi không.
- **Nguyên tắc diễn giải:** Nhãn chỉ là quyết định của bộ lọc tự động (*not recommended*), **không** có kiểm chứng gian lận ⇒ luôn gọi là *bài đánh giá bị bộ lọc Yelp ẩn*.
- **Tư duy thực nghiệm:** Báo cáo trung thực cả kết quả dương tính lẫn âm tính; mọi góc khai phá đều phải chứng minh giá trị vượt qua hành vi tài khoản.

---

## Slide 3: Dữ liệu & Lý do chọn hướng thiết kế

- **Nguồn dữ liệu:** YelpNYC (tập chính) và YelpZip phần ngoài NYC (kiểm tra mở rộng), tải từ Science Data Bank (bản phân phối lại của Rayana & Akoglu, 2015).
- **Đặc điểm chi phối cách làm:**
  - Chỉ có 6 trường gốc, **không có giờ phút** ⇒ không bắt được đột biến trong vài giờ.
  - **Phía người dùng rất thưa** (phần lớn chỉ viết 1–2 bài) ⇒ tìm nhóm user có độ phủ thấp.
  - **Phía nhà hàng rất dày** ⇒ thuận lợi để khai thác góc nhìn đồ thị từ nhà hàng.

---

## Slide 4: Kiến trúc quy trình 6 bước

![Kiến trúc quy trình sáu bước](reports/figures/pipeline_6_steps.png)

- **Hướng làm:** Chia tập theo đúng trình tự thời gian (tại ranh giới Chủ nhật) để mô phỏng bài toán dự đoán tương lai.
- **Tách bạch hai giai đoạn:** Bước 3 tạo đặc trưng song song *không dùng nhãn* → Bước 4 phân tích riêng từng nhánh → Bước 5 hợp nhất chọn mô hình → Bước 6 mở nhãn Test và vùng ngoài NYC đúng **một lần duy nhất**.

---

## Slide 5: Kỷ luật chống rò rỉ & Cách đánh giá

- **Vấn đề phát hiện ở dữ liệu gốc:** Trong từng nhà hàng, bài bị lọc luôn xếp trước bài hiển thị, và thứ tự mã người dùng cũng mang thông tin nhãn.
- **Cách xử lý:**
  - Cấm dùng thứ tự dòng, `review_id` hay `user_id` để phá hòa hoặc cắt ngưỡng.
  - Mọi đặc trưng chỉ nhìn dữ liệu tới hết tuần đăng bài; khóa bằng bộ kiểm thử tự động (*bất biến tương lai, bất biến nhãn, bất biến thứ tự*).
- **Cách đánh giá:** Dùng **AP** làm thước đo chính (hợp dữ liệu lệch), lấy khoảng tin cậy bằng **bootstrap theo cụm người dùng**, so sánh song song **Logistic Regression** (dễ giải thích) và **LightGBM** (mô hình chính) với tham số mặc định.

---

## Slide 6: P1 — Hành vi người dùng & số sao

![Tổng quan nhánh P1 hành vi](reports/figures/behavior_overview.png)

- **Cách làm:** Xây dựng đặc trưng lịch sử người dùng, lịch sử nhà hàng và số sao (luôn loại chính bài đang xét để tránh tự tương quan).
- **Kết luận chính:**
  - **Độ mới tài khoản** là tín hiệu mạnh nhất; bộ lọc gần như phán theo tài khoản thay vì từng bài lẻ.
  - **Điểm mù lớn:** Người dùng chỉ có 1 bài chiếm phần lớn số bài bị lọc nhưng hành vi gần như không phân biệt được ai với ai.
  - Mô hình hành vi **suy giảm theo thời gian**, báo trước cần bổ sung tín hiệu khác và cập nhật dữ liệu mới.

---

## Slide 7: P2 — Văn bản: Phong cách & Bài gần trùng

![Trùng lặp nội dung và đóng góp nhóm đặc trưng P2](reports/figures/text_duplicates_and_models.png)

- **Cách làm:** Kết hợp 3 góc độ văn bản không dùng nhãn — phong cách viết, phát hiện bài gần trùng bằng **MinHash/LSH** trên cụm 3 từ, và nội dung bằng **TF-IDF + SVD** (chọn số chiều nội bộ trên Train).
- **Kết luận chính:**
  - Bài bị ẩn thường **viết ngắn hơn**, diễn đạt chung chung/gay gắt hơn; chữ hoa và ngôi xưng hầu như không có tác dụng phân biệt.
  - Bài gần trùng khá hiếm, nhưng **bài dài mà trùng người khác** có tỷ lệ bị lọc cao vượt trội (cần kiểm soát độ dài để loại nhiễu các câu khen ngắn phổ biến).

---

## Slide 8: P2 — Vì sao văn bản quan trọng nhất?

- **Hướng kiểm chứng:** So sánh riêng P1, riêng P2 và ghép P1 + P2; tách từng nhóm con (phong cách, gần trùng, nội dung SVD) để xem phần nào thật sự có ích.
- **Kết luận chính:**
  - Cả ba nhóm đặc trưng văn bản đều đóng góp tích cực khi ghép vào hành vi.
  - **Bù đúng điểm mù của P1:** Văn bản giúp cải thiện rõ rệt ở nhóm người dùng mới (chỉ có 1 bài) nơi lịch sử hành vi gần như trống.
  - **Lỗi còn lại:** Mô hình vẫn dễ nghi nhầm người dùng mới viết ngắn, và bỏ sót các bài bị lọc của tài khoản lâu năm viết đầy đủ.

---

## Slide 9: P3 — Luật kết hợp & Nhóm đồng đánh giá

![Xu hướng luật P3 và tỷ lệ bị lọc trong nhóm đồng đánh giá](reports/figures/patterns_rules_and_groups.png)

- **Cách làm:** Rời rạc hóa thuộc tính để khai phá tổ hợp phổ biến (**FP-Growth**) và tìm nhóm người dùng đồng đánh giá (**LCM**, cửa sổ 28 ngày). Riêng luật `X ⇒ bị lọc` chỉ dùng phân tích, **không** đưa vào mô hình để tránh lộ nhãn.
- **Kết luận chính:**
  - Luật ngắn (2–3 điều kiện) dễ hiểu và bền hơn luật dài; tổ hợp *1 sao + người dùng mới* nổi bật nhưng **yếu dần theo năm**, trong khi mẫu *ngày đầu + viết ngắn + nhà hàng đông* ổn định hơn.
  - So đúng người dùng cùng mức hoạt động, nhóm đồng đánh giá bị lọc cao hơn rõ rệt — nhưng **độ phủ rất thấp** và thông tin tổ hợp trùng với P1, nên **không giúp cải thiện mô hình chung**.

---

## Slide 10: P4 — Đột biến lưu lượng theo thời gian

![Lưu lượng review theo tuần và hai đợt đột biến nổi bật](reports/figures/anomaly_burst_timeline.png)

![Tỷ lệ bị lọc theo điểm đột biến 30 ngày và theo số bài của user](reports/figures/anomaly_burst_filter_rate.png)

- **Cách làm:** Đo nhịp độ và điểm đột biến theo hai cửa sổ trượt (7 ngày và 30 ngày) dựa trên nền lịch sử trước đó của từng nhà hàng, kết hợp kiểm soát theo số bài của người dùng.
- **Kết luận chính:**
  - Các đợt đột biến mạnh có tỷ lệ bị lọc cao hơn nền, nhưng **gần như tập trung ở người dùng mới (1 bài)**.
  - Nhiều đợt tăng lớn hợp lệ (khai trương, lên báo, khuyến mãi) vẫn được hiển thị bình thường ⇒ **đột biến lưu lượng không đồng nghĩa bị lọc**.

---

## Slide 11: P4 — Vì sao bất thường không nhãn thua mô hình hành vi?

![So sánh AP giữa phương pháp không nhãn P4, có giám sát và P1](reports/figures/anomaly_unsupervised_vs_behavior.png)

- **Cách làm:** Thử các thuật toán phát hiện bất thường không nhãn (**Isolation Forest**, **LOF**) trên đặc trưng thời gian và cả trên tổ hợp `P1 + P4`, rồi đối chiếu với mô hình hành vi P1.
- **Kết luận chính (kết quả âm tính):**
  - Mọi phương pháp không nhãn đều **thua xa** mô hình nền P1, ngay cả khi được cấp đủ đặc trưng hành vi.
  - **Lý do bản chất:** Thuật toán không nhãn tìm điểm *hiếm/ngoại lệ*, trong khi bộ lọc Yelp lại nhắm mạnh vào **tài khoản mới** — vốn là trạng thái *phổ biến nhất* trên nền tảng.

---

## Slide 12: P5 — Quan hệ đồ thị nhìn từ phía nhà hàng

![Hiệu năng tìm lại nhóm giả lập và xếp hạng cụm P5](reports/figures/graph_recovery_and_ranking.png)

- **Hướng làm:** Do phía nhà hàng dày dữ liệu hơn hẳn phía người dùng, nhánh P5 dựng đồ thị giữa các nhà hàng có chung người đánh giá, tách theo **chiều sao**, lọc **mật độ cụm**, và kiểm chứng bằng thí nghiệm bơm nhóm giả lập.
- **Kết luận chính:**
  - Tìm lại nhóm giả lập **tốt hơn hẳn** cách tìm nhóm của P3 vì không bắt mọi thành viên phải cùng đánh giá đủ số nhà hàng.
  - Điểm xếp hạng dựa trên đồ thị ngẫu nhiên giúp đẩy các cụm đáng ngờ lên đầu danh sách ưu tiên.
  - **Điểm yếu:** Khi khách hợp lệ cùng đồng loạt chấm 5 sao, cấu trúc đồ thị chưa đủ để phân biệt động cơ ⇒ nên dùng để **sắp thứ tự xem xét**, không dùng để tự động kết luận.

---

## Slide 13: Bước 5 — Hợp nhất & Cách chọn mô hình chính

![Thang cộng dồn M1-M5 và phép thử bỏ/thêm từng nhánh](reports/figures/models_m1_m5_ablation.png)

- **Cách làm:** Không chỉ ghép cộng dồn M1→M5 (dễ phụ thuộc thứ tự), nhóm thực hiện thêm 3 phép đối chứng: **bỏ từng nhánh khỏi M5**, **thêm từng nhánh vào P1**, và **thêm vào P1+P2**, kèm kiểm tra dao động do seed ngẫu nhiên.
- **Nguyên tắc chọn:** Một nhánh chỉ được xem là tín hiệu chắc chắn khi giúp **cả hai mô hình** (LR và LightGBM).
- **Kết luận:**
  - **Chỉ văn bản (P2)** tạo bước nhảy thực sự ổn định.
  - **Gain cao ≠ có thông tin mới** (như P4: đóng góp phân tách cây lớn nhưng bỏ ra hiệu năng không đổi).
  - Chốt **LightGBM M2 (Hành vi + Văn bản)**: gọn nhẹ hơn M5 nhưng hiệu năng tương đương.

---

## Slide 14: Bước 6 — Kiểm chứng cuối cùng & Khả năng khái quát

![So sánh AP M1-M5 trên 3 tập và AUC M2 theo phân khúc user](reports/figures/test_and_other_region.png)

- **Cách làm:** Khóa toàn bộ mô hình và ngưỡng cắt từ Validation, rồi mở nhãn **Test NYC** và **vùng ngoài NYC** đúng một lần duy nhất (không huấn luyện lại, không chỉnh ngưỡng).
- **Kết luận chính:**
  - Kết quả giữ vững trên dữ liệu mới: **văn bản (P2)** vẫn là nhánh duy nhất cải thiện rõ rệt ở cả ba tập đánh giá.
  - Mô hình **hành vi đơn lẻ (M1)** yếu dần theo thời gian đúng như dự báo, trong khi **M2** ổn định hơn hẳn.
  - Vùng ngoài NYC có điểm số cao hơn **không** có nghĩa mô hình giỏi hơn, mà do tỷ lệ bị lọc nền cao hơn và chênh lệch giữa người dùng mới/cũ dốc hơn.

---

## Slide 15: Kết luận, Giới hạn & Hướng phát triển

- **Trả lời câu hỏi nghiên cứu:**
  - Bài bị bộ lọc Yelp ẩn chủ yếu đến từ **tài khoản mới**, **viết ngắn**, và có xu hướng **chấm 1 sao / trùng nội dung dài** nhiều hơn.
  - **Hành vi + Văn bản (M2)** là sự kết hợp hiệu quả nhất; P3, P4, P5 cho góc nhìn phân tích riêng hữu ích nhưng **không** cải thiện ổn định mô hình LightGBM tổng thể.
  - Ngay cả mô hình tốt nhất vẫn **chưa đủ để thay thế bộ lọc tự động của Yelp**.
- **Giới hạn chính:** Nhãn chỉ phản ánh quyết định của Yelp tại đầu 2015 · thiếu giờ phút · người dùng thưa · hiệu năng giảm dần theo thời gian.
- **Hướng phát triển:** Huấn luyện lại định kỳ theo cửa sổ trượt · thử biểu diễn văn bản dễ giải thích hơn SVD · kiểm chứng P5 trên các đợt tăng hợp lệ kéo dài nhiều tuần.
