"""P2: văn bản có thêm thông tin ngoài hành vi không, review gần trùng có hay bị ẩn hơn không."""
import streamlit as st

from frontend import charts, data, layout
from frontend.text import dec, num, pct, say

MODELS = {"P1": "Chỉ hành vi (P1)", "P2": "Chỉ văn bản (P2)", "P1+P2": "Hành vi + văn bản"}
STYLE = ["txt_n_words", "txt_n_sentences", "txt_exclaim_per_sentence", "txt_upper_ratio", "txt_first_singular_ratio"]


def _duplicates() -> None:
    st.header("Review gần trùng có hay bị ẩn hơn không?")
    d = data.load("text_duplicate_rate")
    d = d.assign(label=d["mean"].map(pct) + "  ·  " + d["size"].map(num) + " review")
    names = {"max_sim": "Độ giống cao nhất", "size": "Số review", "mean": "Bị ẩn"}
    for col, (split, name) in zip(st.columns([1.2, 1]), {"train": "Train", "val": "Validation"}.items()):
        with col:
            st.markdown(f"**{name}**")
            layout.chart(charts.bars(d[d["split"] == split], "max_sim", "mean", charts.HIDDEN, label="label", order=data.SIMILARITY,
                                     x_max=1.4, ticks=[0, 0.5, 1], title="Tỷ lệ bị ẩn",
                                     tips={"max_sim": ("Độ giống cao nhất", ""), "mean": ("Bị ẩn", ".1%"), "size": ("Số review", ",.0f")}))
    st.markdown("Độ giống so với mọi review đã có tới hết tuần đó. Review chép lại bị ẩn nhiều hơn hẳn, nhưng rất hiếm.")
    with st.expander("Xem bảng số"):
        layout.table(d, {"split": "Tập", **names}, {"size": num, "mean": pct})

    st.markdown("**Càng dài mà vẫn trùng của người khác thì càng hay bị ẩn**")
    d = data.load("text_duplicate_by_length")
    d = d.assign(label=d["mean"].map(pct) + "  ·  " + d["size"].map(num) + " review")
    layout.chart(charts.bars(d, "length", "mean", {"giống review của user khác": charts.HIDDEN, "còn lại": charts.MUTED}, by="kind",
                             label="label", order=data.LENGTHS, x_max=1, title="Tỷ lệ bị ẩn (Train và Validation)",
                             tips={"length": ("Độ dài", ""), "kind": ("Loại", ""), "mean": ("Bị ẩn", ".1%"), "size": ("Số review", ",.0f")}),
                 d, {"length": "Độ dài", "kind": "Loại", "size": "Số review", "sum": "Số bị ẩn", "mean": "Bị ẩn"},
                 {"size": num, "sum": num, "mean": pct})


def _models() -> None:
    st.header("Văn bản có thêm gì ngoài hành vi?")
    d = data.load("text_models")
    d = d[d["model"].isin(MODELS) & (d["algorithm"] == "LightGBM")]
    d = d.assign(name=d["model"].map(MODELS), label=d["ap"].map(dec))
    rate = d["filter_rate"].iloc[0]
    layout.chart(charts.intervals(d, "name", "ap", "ap_lo", "ap_hi", charts.MODEL, order=list(MODELS.values()), domain=(0, 0.3),
                                  title="AP trên Validation (LightGBM)", label="label", ref=(rate, f"đoán bừa {dec(rate)}"),
                                  tips={"name": ("Đặc trưng", ""), "ap": ("AP", ".3f"), "auc": ("AUC", ".3f")}),
                 d, {"name": "Đặc trưng", "n_features": "Số cột", "ap": "AP", "ap_lo": "Từ", "ap_hi": "Đến", "auc": "AUC"},
                 dict.fromkeys(["ap", "ap_lo", "ap_hi", "auc"], dec))
    s = data.pick(data.load("text_segments"), by="số review của user", group="1 review")
    st.markdown(f"Văn bản giúp đúng chỗ hành vi bí: ở user chỉ có 1 review, AP tăng từ {dec(s['ap_P1'])} lên {dec(s['ap_P1+P2'])}.")


def _style() -> None:
    st.header("Review bị ẩn viết khác thế nào?")
    t = data.load("text_terms").assign(size=lambda x: x["coef"].abs(), label="")
    sides = [("bị lọc", "Từ nghiêng về phía bị ẩn", charts.HIDDEN), ("hiển thị", "Từ nghiêng về phía hiển thị", charts.SHOWN)]
    for col, (side, name, color) in zip(st.columns(2, gap="large"), sides):
        g = t[t["side"] == side].nlargest(12, "size")
        with col:
            st.markdown(f"**{name}**")
            layout.chart(charts.bars(g, "term", "size", color, label="label", order=list(g["term"]), fmt=".1f", x_max=1.7,
                                     title="Độ nghiêng (hệ số LR, bỏ dấu)", tips={"term": ("Từ", ""), "coef": ("Hệ số", ".2f")}))
    st.markdown("Phía bị ẩn nói chung chung hoặc gay gắt. Phía hiển thị nói chi tiết món ăn và dè dặt hơn. Mục \"s\" là phần đuôi của \"'s\" khi tách từ.")
    with st.expander("Xem bảng số, đủ 30 từ mỗi phía"):
        layout.table(t.assign(side=t["side"].map(say)), {"side": "Phía", "term": "Từ", "coef": "Hệ số"}, {"coef": lambda x: dec(x, 2)})
    s = data.load("text_style").set_index("feature").loc[STYLE].reset_index()
    layout.table(s, {"meaning": "Trung bình mỗi review", "mean_filtered": "Bị ẩn", "mean_shown": "Hiển thị", "auc_val": "AUC (Validation)"},
                 {"mean_filtered": lambda x: dec(x, 2), "mean_shown": lambda x: dec(x, 2), "auc_val": dec})
    st.caption("AUC gần 0,5 nghĩa là cột đó gần như không phân biệt được hai phía. Chữ hoa và ngôi xưng là kết quả âm tính.")


def _errors() -> None:
    st.header("Mô hình sai kiểu gì?")
    e = data.load("text_errors")
    layout.table(e.assign(kind=e["kind"].map(say)),
                 {"kind": "Kiểu", "n_reviews": "Số review", "single_review_user": "Của user 1 review", "beh_n_reviews": "User đã viết (TB)",
                  "beh_days_since_first": "User hoạt động, ngày (TB)", "txt_n_words": "Số từ (TB)"},
                 {"n_reviews": num, "single_review_user": lambda x: pct(x, 0), "beh_n_reviews": lambda x: dec(x, 1),
                  "beh_days_since_first": num, "txt_n_words": num})
    wrong = data.pick(e, kind="hiển thị, mô hình báo nhầm")
    flagged = wrong["n_reviews"] + data.pick(e, kind="bị lọc, mô hình bắt được")["n_reviews"]
    st.markdown(f"Mô hình gần như coi \"người mới, viết ngắn\" là đáng ngờ, nên **oan cho người dùng mới bình thường**: "
                f"{pct(wrong['single_review_user'], 0)} số báo nhầm là của user chỉ có 1 review.")
    st.caption(f"Bảng này coi {num(flagged)} review điểm cao nhất là bị nghi, bằng đúng số review bị ẩn trên Validation. Hai dòng \"bỏ sót "
               "hẳn\" và \"đúng\" chỉ đếm nửa điểm thấp. Trang Kết quả mô hình dùng ngưỡng đã chốt nên số khác.")


def render() -> None:
    d = data.load("text_models")
    both, beh = (data.pick(d, model=m, algorithm="LightGBM") for m in ("P1+P2", "P1"))
    copies = data.pick(data.load("text_duplicate_by_length"), length="trên 50 từ", kind="giống review của user khác")
    layout.header("P2. Văn bản", "Văn bản có thêm thông tin ngoài hành vi không? Review gần trùng có hay bị ẩn hơn không?",
                  f"**Có, cả hai.** Thêm văn bản, AP tăng từ {dec(beh['ap'])} lên {dec(both['ap'])} trên Validation. Review trên 50 từ mà gần "
                  f"trùng của user khác bị ẩn {pct(copies['mean'])}, nhưng chỉ có {num(copies['size'])} review như vậy.")
    _duplicates()
    _models()
    _style()
    _errors()
    layout.limits("Trùng văn bản cũng có thể do một người đăng lại bằng tài khoản khác.",
                  "100 chiều nội dung không đọc được ý nghĩa từng chiều. Bảng từ ngữ lấy từ một mô hình riêng.",
                  "Cách tìm gần trùng có thể sót khoảng 13% số cặp giống sát 0,5. Từ 0,7 trở lên gần như không sót.")
