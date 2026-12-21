"""P4: đợt tăng review đột ngột có nhiều review bị ẩn không, phương pháp không nhãn bắt được bao nhiêu."""
import streamlit as st

from frontend import charts, data, layout
from frontend.text import day, dec, num, pct

IN, OUT = "trong đợt đột biến", "bình thường"
WINDOWS = {"7 ngày": "7 ngày (cnt>=3, ratio>=2.0)", "30 ngày": "30 ngày (cnt>=5, ratio>=1.8)"}
NAMED = {("3962", "val"), ("2440", "val"), ("4083", "train"), ("3237", "train"), ("286", "train")}
MODELS = {"LightGBM đủ P1": "Hành vi (P1), có học từ nhãn",
          "không nhãn: Isolation Forest (tmp_prd_*)": "Isolation Forest, nhịp của nhà hàng",
          "không nhãn: đột biến nhà hàng z 7 ngày": "Điểm đột biến 7 ngày",
          "không nhãn: đột biến nhà hàng z 30 ngày": "Điểm đột biến 30 ngày",
          "không nhãn: Isolation Forest (tmp_*)": "Isolation Forest, cả user",
          "không nhãn: LOF (tmp_*)": "LOF, cả user"}


def _by_user() -> None:
    st.header("Ai làm tỷ lệ tăng lên?")
    d = data.load("anomaly_burst_by_user").assign(label=lambda x: x["filter_rate"].map(pct) + "  ·  " + x["n_reviews"].map(num) + " review")
    layout.chart(charts.bars(d, "user", "filter_rate", {IN: charts.HIDDEN, OUT: charts.MUTED}, by="burst", lo="rate_lo", hi="rate_hi",
                             label="label", order=data.USERS, title="Tỷ lệ bị ẩn (Train và Validation)",
                             tips={"user": ("User có", ""), "burst": ("", ""), "filter_rate": ("Bị ẩn", ".1%"), "rate_lo": ("Từ", ".1%"),
                                   "rate_hi": ("Đến", ".1%"), "n_reviews": ("Số review", ",.0f")}),
                 d, {"user": "User có", "burst": "Nhóm", "n_reviews": "Số review", "filter_rate": "Bị ẩn", "rate_lo": "Từ", "rate_hi": "Đến"},
                 {"n_reviews": num, "filter_rate": pct, "rate_lo": pct, "rate_hi": pct})
    st.markdown("Gần như toàn bộ mức tăng nằm ở **user chỉ có 1 review**. Ở ba nhóm còn lại, trong và ngoài đợt không khác nhau rõ.")


def _threshold() -> None:
    st.header("Đợt càng mạnh thì càng nhiều review bị ẩn?")
    a, b = st.columns([1, 2])
    with a:
        window = layout.choose("Cửa sổ", list(WINDOWS), "burst_window")
    z = b.select_slider("Điểm đột biến z tối thiểu", [2.0, 2.5, 3.0, 4.0], value=2.5, format_func=lambda v: dec(v, 1), key="burst_z")
    d = data.load("anomaly_burst_thresholds")
    d = d[(d["window"] == WINDOWS[window]) & (d["z_threshold"] == z)]
    for col, (split, name) in zip(st.columns(2, gap="large"), {"train": "Train", "val": "Validation"}.items()):
        r = data.pick(d, split=split)
        with col:
            st.metric(f"{name}: tỷ lệ bị ẩn trong đợt", pct(r["filter_rate"], 2), border=True)
            st.markdown(f"{num(r['n_reviews'])} review ({dec(r['pct_reviews'], 1)}% của tập) ở {num(r['n_restaurants'])} nhà hàng. Tỷ lệ chung là "
                        f"{pct(r['filter_rate'] / r['lift'], 2)}.\n\nBỏ nhà hàng `{r['top_restaurant']}` góp nhiều nhất "
                        f"({num(r['top_n_filtered'])} review bị ẩn) thì còn **{pct(r['filter_rate_without_top'], 2)}**.")
    st.markdown("Kéo ngưỡng lên 4 với cửa sổ 7 ngày để thấy tỷ lệ cao trên Validation dựa nhiều vào một nhà hàng.")


def _episodes() -> None:
    st.header("Đợt lớn chưa chắc nhiều review bị ẩn")
    d = data.load("anomaly_burst_episodes").astype({"product_id": str})
    d["when"] = d["start_week"].str[5:7] + "/" + d["start_week"].str[:4]
    d["first"], d["last"] = d["start_week"].map(day), d["end_week"].map(day)
    d["label"] = [f"{p} ({w})" if (p, s) in NAMED else "" for p, s, w in zip(d["product_id"], d["split"], d["when"])]
    rate = data.comparison().query("set == @data.VAL")["filter_rate"].iloc[0]
    layout.chart(charts.scatter(d, "n_reviews", "filter_rate", charts.HIDDEN, label="label", x_title="Số review trong đợt",
                                y_title="Tỷ lệ bị ẩn", ref=(rate, f"mức chung trên Validation {pct(rate)}"),
                                tips={"product_id": ("Nhà hàng", ""), "first": ("Từ tuần", ""), "last": ("Đến tuần", ""),
                                      "n_reviews": ("Số review", ",.0f"), "filter_rate": ("Bị ẩn", ".1%"),
                                      "single_review_user_share": ("Của user 1 review", ".1%")}),
                 d, {"product_id": "Nhà hàng", "start_week": "Từ tuần", "end_week": "Đến tuần", "n_reviews": "Số review", "n_filtered": "Bị ẩn",
                     "filter_rate": "Tỷ lệ bị ẩn", "single_review_user_share": "Của user 1 review", "max_burst_z_7d": "z 7 ngày cao nhất"},
                 {"start_week": day, "end_week": day, "n_reviews": num, "n_filtered": num, "filter_rate": pct, "single_review_user_share": pct,
                  "max_burst_z_7d": lambda x: dec(x, 1)})
    hot, calm = data.pick(d, product_id="3962"), data.pick(d, product_id="4083")
    st.markdown(f"20 đợt lớn nhất. Nhà hàng `3962` có {num(hot['n_reviews'])} review trong đợt, {pct(hot['filter_rate'])} bị ẩn. Nhà hàng `4083` có "
                f"đợt lớn hơn ({num(calm['n_reviews'])} review) mà chỉ {pct(calm['filter_rate'])} bị ẩn. Khai trương, lên báo hay khuyến mãi cũng "
                "tạo ra đợt tăng, nên đột biến không phải bằng chứng.")


def _unsupervised() -> None:
    st.header("Không dùng nhãn thì đoán được bao nhiêu?")
    d = data.load("anomaly_models").set_index("model").loc[list(MODELS)].reset_index()
    d = d.assign(name=d["model"].map(MODELS), label=d["ap"].map(dec), kind=["P1"] + ["không nhãn"] * (len(MODELS) - 1))
    layout.chart(charts.intervals(d, "name", "ap", "ap_lo", "ap_hi", {"P1": charts.MODEL, "không nhãn": charts.MUTED}, by="kind",
                                  order=list(MODELS.values()), domain=(0, 0.25), title="AP trên Validation", label="label",
                                  ref=(d["filter_rate"].iloc[0], f"đoán bừa {dec(d['filter_rate'].iloc[0])}"),
                                  tips={"name": ("Cách đoán", ""), "ap": ("AP", ".3f"), "auc": ("AUC", ".3f")}),
                 d, {"name": "Cách đoán", "ap": "AP", "ap_lo": "Từ", "ap_hi": "Đến", "auc": "AUC"},
                 dict.fromkeys(["ap", "ap_lo", "ap_hi", "auc"], dec))
    st.markdown("**Rất ít, đây là kết quả âm tính rõ ràng.** Các phương pháp này tìm cái hiếm, trong khi user mới, nhóm bị ẩn nhiều nhất, lại là "
                "trường hợp phổ biến nhất trên Yelp.")


def render() -> None:
    d = data.load("anomaly_burst_rate")
    d = d[(d["split"] == "val") & (d["criterion"] == "đột biến 7 ngày")]
    a, b = data.pick(d, group=IN), data.pick(d, group=OUT)
    layout.header("P4. Đột biến", "Các đợt tăng review đột ngột có chứa nhiều review bị ẩn không? Phương pháp không nhãn bắt được bao nhiêu?",
                  f"**Có nhiều hơn một chút, chủ yếu do user mới.** Trên Validation, {pct(a['filter_rate'], 2)} review trong đợt đột biến 7 ngày bị ẩn "
                  f"({num(a['n_reviews'])} review), ngoài đợt là {pct(b['filter_rate'], 2)}. Phương pháp không nhãn thua xa hành vi.")
    _by_user()
    _threshold()
    _episodes()
    _unsupervised()
    layout.limits("Dữ liệu chỉ có ngày, không có giờ, nên không thấy được các đợt dồn trong vài phút hay vài giờ.",
                  "Khoảng tin cậy lấy mẫu theo user, chưa tính việc review dồn vào ít nhà hàng.",
                  "Nhà hàng mới chưa đủ lịch sử để tính đột biến lại có tỷ lệ bị ẩn cao, nên phải đọc riêng.")
