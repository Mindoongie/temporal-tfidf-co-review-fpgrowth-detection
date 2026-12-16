# Báo cáo kiểm tra dữ liệu thô — yelpnyc

## Tổng quan

| Chỉ số | Giá trị |
|---|---|
| Số review | 354,363 |
| Số user | 158,982 |
| Số sản phẩm | 914 |
| Khoảng thời gian | 2004-10-20 → 2015-01-07 |
| Tỷ lệ bị lọc (label=1) | 10.27% |
| Review text rỗng | 0 |
| Độ dài text trung vị (ký tự) | 469 |
| Dòng có text trùng hoàn toàn | 1,359 |
| Dòng trùng (user, product, ngày) | 0 |
| % user có < 3 review | 81.80% |
| % review do user < 3 review viết | 43.65% |
| Bậc user: trung vị / max | 1 / 180 |
| Bậc sản phẩm: trung vị / max | 218 / 7,378 |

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
| 1 | 317,977 |
| -1 | 36,386 |

## Phân bố số sao

| rating | Số dòng |
|---|---|
| 1 | 14,074 |
| 2 | 20,488 |
| 3 | 46,994 |
| 4 | 133,350 |
| 5 | 139,457 |

## Theo năm

| Năm | Số review | Tỷ lệ bị lọc |
|---|---|---|
| 2004 | 3 | 0.00% |
| 2005 | 302 | 11.59% |
| 2006 | 1,683 | 6.00% |
| 2007 | 5,034 | 4.87% |
| 2008 | 10,652 | 6.99% |
| 2009 | 20,044 | 9.79% |
| 2010 | 33,262 | 9.88% |
| 2011 | 47,302 | 11.65% |
| 2012 | 54,899 | 11.04% |
| 2013 | 74,618 | 10.75% |
| 2014 | 104,054 | 9.85% |
| 2015 | 2,510 | 6.53% |
