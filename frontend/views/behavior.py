"""P1: chỉ với hành vi và số sao, đoán được bộ lọc tới đâu."""
import streamlit as st

from frontend import charts, data, layout
from frontend.text import dec, num, pct

TRAINED = {"2012-01-01": "train tới hết 2011", "2013-01-01": "train tới hết 2012", "2014-01-01": "train tới hết 2013"}


def _filter_rate() -> None:
    st.header("Ai bị ẩn nhiều nhất?")
    d = data.load("behavior_filter_rate")
    d = d.assign(label=d["mean"].map(pct), sao=d["sao"].astype(str) + " sao")
    layout.chart(charts.heatmap(d, "sao", "user", "mean", label="label", x_title="Số sao của review",
                                y_title="User đã viết", y_order=data.USERS,
                                tips={"user": ("User đã viết", ""), "sao": ("Số sao", ""), "mean": ("Bị ẩn", ".1%"),
                                      "size": ("Số review", ",.0f")}),
                 d, {"user": "User đã viết", "sao": "Số sao", "size": "Số review", "mean": "Bị ẩn"}, {"size": num, "mean": pct})
    st.markdown("Tỷ lệ review bị ẩn trên Train. Ở mọi mức sao, user viết càng nhiều thì càng ít bị ẩn.")
    u = data.load("behavior_label_by_user").set_index("labels_of_user")
    share = u["share_users"]
    st.markdown(f"**Bộ lọc gần như phán theo tài khoản.** Trong {num(u['users'].sum())} user có từ 2 review trở lên, "
                f"{pct(share['mọi review hiển thị'])} có mọi review được hiển thị, {pct(share['mọi review bị lọc'])} có mọi review "
                f"bị ẩn, chỉ {pct(share['lẫn lộn'])} lẫn lộn (Train và Validation).")


def _importance() -> None:
    st.header("Đặc trưng nào quan trọng nhất?")
    every = data.load("behavior_importance")
    d = every.nlargest(8, "ap_drop").assign(label=lambda x: x["ap_drop"].map(dec))
    layout.chart(charts.bars(d, "meaning", "ap_drop", charts.MODEL, label="label", order=list(d["meaning"]), fmt=".3f",
                             title="AP giảm khi xáo trộn cột này",
                             tips={"meaning": ("Đặc trưng", ""), "ap_drop": ("AP giảm", ".4f"), "gain": ("Phần gain", ".1%")}),
                 every, {"meaning": "Đặc trưng", "ap_drop": "AP giảm khi xáo", "gain": "Gain LightGBM", "lr_coef": "Hệ số LR"},
                 {"ap_drop": lambda x: dec(x, 4), "gain": pct, "lr_coef": dec})
    st.markdown("Các cột về lịch sử user liên quan chặt với nhau, nên xáo từng cột đánh giá thấp vai trò của mỗi cột.")


def _segments() -> None:
    st.header("Khó nhất ở đâu?")
    d = data.load("behavior_segments").assign(label=lambda x: x["auc"].map(dec))
    layout.chart(charts.intervals(d, "user", "auc", "auc_lo", "auc_hi", charts.MODEL, order=data.USERS, domain=(0.45, 1.05), fmt=".1f",
                                  title="AUC trên Validation", label="label", ref=(0.5, "đoán bừa 0,5"),
                                  tips={"user": ("User có", ""), "auc": ("AUC", ".3f"), "n_reviews": ("Số review", ",.0f"),
                                        "filter_rate": ("Bị ẩn", ".1%"), "share_of_filtered": ("Chiếm trong số bị ẩn", ".1%")}),
                 d, {"user": "User có", "n_reviews": "Số review", "filter_rate": "Bị ẩn", "share_of_filtered": "Chiếm trong số bị ẩn",
                     "ap": "AP", "auc": "AUC"},
                 {"n_reviews": num, "filter_rate": pct, "share_of_filtered": pct, "ap": dec, "auc": dec})
    one = data.pick(d, user=data.USERS[0])
    st.markdown(f"User mới có 1 review chiếm **{pct(one['share_of_filtered'], 0)}** số review bị ẩn, nhưng hành vi gần như không phân "
                f"biệt được ai với ai trong nhóm này (AUC {dec(one['auc'])}).")


def _drift() -> None:
    st.header("Mô hình cũ dần theo thời gian")
    d = data.load("behavior_drift")
    d = d.assign(trained=d["train_before"].map(TRAINED))
    colors = dict(zip(TRAINED.values(), ["#c2c2c2", charts.MUTED, charts.MODEL]))
    layout.chart(charts.lines(d, "quarter", "auc", "trained", colors, fmt=".2f", title="AUC", domain=(0.65, 0.8),
                              tips={"quarter": ("Quý", ""), "trained": ("Mô hình", ""), "auc": ("AUC", ".3f"),
                                    "n_reviews": ("Số review", ",.0f")}),
                 d, {"trained": "Mô hình", "quarter": "Quý", "n_reviews": "Số review", "filter_rate": "Bị ẩn", "ap": "AP", "auc": "AUC"},
                 {"n_reviews": num, "filter_rate": pct, "ap": dec, "auc": dec})
    st.markdown("Train thêm dữ liệu mới giúp được một phần. Quý 3/2014 chỉ tính tới 20/07, là hết Validation. Trục bắt đầu từ 0,65 để "
                "thấy rõ mức giảm.")


def render() -> None:
    models = data.load("behavior_models")
    best, rule = (data.pick(models, model=m) for m in ("LightGBM đủ P1", "luật: user ít review hơn"))
    layout.header("P1. Hành vi", "Chỉ với hành vi và số sao, đoán được bộ lọc Yelp tới đâu? Đặc trưng nào quan trọng nhất?",
                  f"**Gấp đôi đoán bừa, và tín hiệu mạnh nhất là độ mới của tài khoản.** LightGBM đạt AP {dec(best['ap'])} trên "
                  f"Validation, đoán bừa là {dec(best['filter_rate'])}. Luật đơn giản \"user càng ít review càng đáng ngờ\" đã đạt "
                  f"{dec(rule['ap'])}.")
    _filter_rate()
    _importance()
    _segments()
    _drift()
    old = data.pick(data.load("behavior_segments"), user=data.USERS[-1])
    layout.limits("Nhãn phản ánh trạng thái lúc thu thập (đầu 2015), còn đặc trưng chỉ nhìn tới tuần viết review.",
                  f"Nhóm user từ 10 review chỉ có {num(old['filtered_users'])} tài khoản có review bị ẩn, nên số của nhóm này dao động mạnh.")
