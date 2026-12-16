# Báo cáo kiểm tra dữ liệu thô — yelpzip_nonnyc

## Tổng quan

| Chỉ số | Giá trị |
|---|---|
| Số review | 254,095 |
| Số user | 115,502 |
| Số sản phẩm | 4,130 |
| Khoảng thời gian | 2005-02-15 → 2015-01-10 |
| Tỷ lệ bị lọc (label=1) | 17.34% |
| Review text rỗng | 0 |
| Độ dài text trung vị (ký tự) | 453 |
| Dòng có text trùng hoàn toàn | 760 |
| Dòng trùng (user, product, ngày) | 0 |
| % user có < 3 review | 82.29% |
| % review do user < 3 review viết | 44.15% |
| Bậc user: trung vị / max | 1 / 191 |
| Bậc sản phẩm: trung vị / max | 21 / 2,959 |

## Trường bắt buộc

| Trường | Có | Tỷ lệ null |
|---|---|---|
| `review_id` | ✅ | 0.00% |
| `user_id` | ✅ | 0.00% |
| `product_id` | ✅ | 0.00% |
| `timestamp` | ✅ | 0.00% |
| `text` | ✅ | 0.00% |
| `label` | ✅ | 0.00% |

## Nhãn gốc

| label_raw | Số dòng |
|---|---|
| 1 | 210,042 |
| -1 | 44,053 |

## Phân bố số sao

| rating | Số dòng |
|---|---|
| 1 | 21,521 |
| 2 | 22,494 |
| 3 | 36,123 |
| 4 | 84,050 |
| 5 | 89,907 |

## Theo năm

| Năm | Số review | Tỷ lệ bị lọc |
|---|---|---|
| 2005 | 125 | 5.60% |
| 2006 | 569 | 5.98% |
| 2007 | 2,502 | 9.59% |
| 2008 | 6,129 | 11.65% |
| 2009 | 11,861 | 15.17% |
| 2010 | 21,304 | 16.19% |
| 2011 | 32,908 | 19.14% |
| 2012 | 42,984 | 19.17% |
| 2013 | 56,596 | 18.29% |
| 2014 | 76,605 | 16.46% |
| 2015 | 2,512 | 12.34% |
