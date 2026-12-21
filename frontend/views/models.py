"""Kết quả mô hình: có giữ được không, nhánh nào đóng góp, dùng để lọc thì sao, mạnh yếu ở đâu."""
import pandas as pd
import streamlit as st

from frontend import charts, data, layout
from frontend.text import dec, num, pct, signed

NAMES = {"M1": "M1: P1", "M2": "M2: + P2", "M3": "M3: + P3", "M4": "M4: + P4", "M5": "M5: + P5"}
LADDER, DROP, ON_P1, ON_P12 = "Thêm dần M1 → M5", "Bỏ từng nhánh khỏi M5", "P1 + từng nhánh", "P1+P2 + từng nhánh"
SURE, UNSURE = "khoảng không chứa 0", "khoảng chứa 0: chưa thấy khác"


def _stable(alg: str) -> None:
    st.header("1. Kết quả có giữ được trên dữ liệu mới không?")
    d = data.comparison()
    d = d[d["algorithm"] == alg]
    d = d.assign(name=d["model"].map(NAMES), label=d["ap"].map(dec),
                 kind=(d["model"] == data.MAIN_MODEL).map({True: "chính", False: "khác"}))
    top = d["ap_hi"].max() * 1.18
    for col, name in zip(st.columns([1.25, 1, 1]), data.SETS):
        g = d[d["set"] == name]
        rate = g["filter_rate"].iloc[0]
        with col:
            st.markdown(f"**{name}**")
            layout.chart(charts.intervals(
                g, "name", "ap", "ap_lo", "ap_hi", {"chính": charts.MODEL, "khác": charts.MUTED}, by="kind", legend=False,
                order=list(NAMES.values()), domain=(0, top), title="AP", label="label", filled=alg == "LightGBM",
                y_labels=name == data.VAL, ref=(rate, f"đoán bừa {dec(rate)}"),
                tips={"name": ("Mô hình", ""), "ap": ("AP", ".3f"), "ap_lo": ("Từ", ".3f"), "ap_hi": ("Đến", ".3f"),
                      "auc": ("AUC", ".3f")}))
    m = d[d["model"] == data.MAIN_MODEL].set_index("set")
    st.markdown(
        f"Mô hình chính **M2** (chấm tím) giữ được trên Test NYC: AP {dec(m['ap'][data.TEST])}, so với {dec(m['ap'][data.VAL])} "
        f"trên Validation. Vạch ngang ở mỗi chấm là khoảng tin cậy 95%.\n\n"
        f"**AP ngoài NYC cao hơn chủ yếu vì vùng này có nhiều review bị ẩn hơn** ({pct(m['filter_rate'][data.OTHER])} so với "
        f"{pct(m['filter_rate'][data.TEST])}), không có nghĩa mô hình giỏi hơn ở đó. Hãy so mỗi chấm với vạch đoán bừa của chính ô đó.")
    t = d[d["set"] == data.TEST].set_index("model")["ap"]
    if t.idxmax() != data.MAIN_MODEL:
        st.markdown(f"{t.idxmax()} có AP cao nhất trên Test ({dec(t.max())}), nhưng mô hình chính vẫn là M2 vì đã chốt trước khi mở "
                    "Test. Đổi theo Test là chọn mô hình bằng Test.")
    with st.expander("Xem bảng số"):
        layout.table(d, {"set": "Tập", "name": "Mô hình", "ap": "AP", "ap_lo": "AP từ", "ap_hi": "AP đến", "auc": "AUC",
                         "filter_rate": "Đoán bừa"}, dict.fromkeys(["ap", "ap_lo", "ap_hi", "auc", "filter_rate"], dec))


def _delta_chart(d: pd.DataFrame, domain: tuple[float, float], y_labels: bool = True, legend: bool = True):
    d = d.assign(sure=((d["dap_lo"] > 0) | (d["dap_hi"] < 0)).map({True: SURE, False: UNSURE}), label=d["dap"].map(signed))
    return charts.intervals(d, "name", "dap", "dap_lo", "dap_hi", {SURE: charts.MODEL, UNSURE: charts.MUTED}, by="sure", legend=legend,
                            order=list(d["name"]), domain=domain, fmt="+.2f", title="Chênh AP", label="label", ref=(0, ""),
                            y_labels=y_labels, tips={"name": ("So sánh", ""), "dap": ("Chênh AP", "+.4f"),
                                                     "dap_lo": ("Từ", "+.4f"), "dap_hi": ("Đến", "+.4f"), "sure": ("Đọc là", "")})


def _single_branch(alg: str, test: str) -> pd.DataFrame:
    """Các dòng của một phép thử chỉ đo trên Validation. M2 chính là P1+P2, M3 chính là P1+P2+P3."""
    d = data.load("models_comparison")
    d = d[d["algorithm"] == alg]
    if test == DROP:
        return d[d["test"] == "bỏ từng nhánh"].assign(name=lambda x: x["model"])
    base, same = ("P1", "M2") if test == ON_P1 else ("P1+P2", "M3")
    d = d[(d["test"] == test) | (d["model"] == same)].sort_values("features")
    return d.assign(name=base + " + " + d["features"].str.removeprefix(base + "+"))


def _contribution(alg: str) -> None:
    st.header("2. Nhánh nào thật sự đóng góp?")
    test = layout.choose("Phép thử", [LADDER, DROP, ON_P1, ON_P12], "contribution")
    names = {"name": "So sánh", "dap": "Chênh AP", "dap_lo": "Từ", "dap_hi": "Đến"}
    if test == LADDER:
        d = data.comparison()
        d = d[(d["algorithm"] == alg) & (d["model"] != "M1")]
        d = d.assign(name="thêm " + d["model"].str.replace("M", "P"))
        low, high = min(d["dap_lo"].min(), 0), d["dap_hi"].max()
        for col, name in zip(st.columns([1.2, 1, 1]), data.SETS):
            with col:
                st.markdown(f"**{name}**")
                layout.chart(_delta_chart(d[d["set"] == name], (low - 0.005, high * 1.4), name == data.VAL, legend=False))
        st.markdown("Mỗi dòng so với bậc ngay trước nó. Chấm tím là khoảng tin cậy không chứa 0, chấm xám là chưa thấy khác. "
                    "**Chỉ P2 (văn bản) tăng rõ ở cả hai thuật toán và cả ba tập.** Mức tăng nhỏ của P4 với LightGBM trên Test NYC "
                    "không lặp lại ở hai tập kia.")
        names = {"set": "Tập", **names}
    else:
        d = _single_branch(alg, test)
        low, high = min(d["dap_lo"].min(), 0), max(d["dap_hi"].max(), 0)
        layout.chart(_delta_chart(d, (low - 0.08 * (high - low), high + 0.2 * (high - low))))
        st.markdown("Chỉ đo trên Validation NYC. " + (
            "Bỏ một nhánh mà AP giảm (chấm nằm bên trái vạch 0) thì nhánh đó có đóng góp riêng."
            if test == DROP else "Chấm nằm bên phải vạch 0 là nhánh đó giúp thêm."))
    with st.expander("Xem bảng số"):
        layout.table(d, names, dict.fromkeys(["dap", "dap_lo", "dap_hi"], lambda x: signed(x, 4)))


def _filtering(alg: str) -> None:
    st.header("3. Dùng để lọc review thì sao?")
    name = layout.choose("Tập", list(data.SETS), "filtering", data.TEST)
    t = data.operating_points()
    t = t[(t["algorithm"] == alg) & (t["set"] == name)]
    p = data.pick(t, model=data.MAIN_MODEL)
    tops = (500, 1000, 5000)
    d = pd.DataFrame({"k": [f"{num(k)} review đầu" for k in tops], "precision": [p[f"precision@{k}"] for k in tops]})
    d["label"] = d["precision"].map(pct)
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.markdown("**Tỷ lệ đúng trong các review M2 nghi nhất**")
        layout.chart(charts.bars(d, "k", "precision", charts.MODEL, label="label", order=list(d["k"]),
                                 ref=(p["filter_rate"], f"đoán bừa {pct(p['filter_rate'])}"),
                                 tips={"k": ("Lấy", ""), "precision": ("Đúng là bị ẩn", ".1%")}))
    with right:
        st.markdown("**Ở ngưỡng đã chốt từ Validation**")
        st.markdown(f"- M2 gắn cờ **{pct(p['flagged'])}** số review.\n- Bắt được **{pct(p['recall'])}** số review bị ẩn.\n"
                    f"- Trong số bị gắn cờ, **{pct(1 - p['precision'])}** thực ra được Yelp hiển thị.")
    st.markdown("Mô hình xếp hạng tốt hơn đoán bừa nhiều, nhưng vẫn báo nhầm quá nhiều để thay bộ lọc.")
    with st.expander("Xem bảng số"):
        layout.table(t, {"model": "Mô hình", "flagged": "Gắn cờ", "precision": "Precision", "recall": "Recall",
                         "precision@500": "Đúng trong 500", "precision@1000": "Đúng trong 1.000", "precision@5000": "Đúng trong 5.000"},
                     dict.fromkeys(["flagged", "precision", "recall", "precision@500", "precision@1000", "precision@5000"], pct))


def _segments() -> None:
    st.header("4. Mô hình mạnh yếu ở đâu?")
    metric = layout.choose("Thước đo", ["AP", "AUC"], "segment_metric").lower()
    s = data.segments()
    s = s[s["model"] == data.MAIN_MODEL]
    d = s[s["set"].isin([data.VAL, data.TEST])]
    st.markdown("**M2 theo số review user đã viết (LightGBM)**")
    layout.chart(charts.dumbbell(
        d, "user", metric, "set", {data.VAL: charts.MUTED, data.TEST: charts.MODEL}, order=data.USERS, fmt=".1f",
        title=metric.upper(), domain=(0, 0.6) if metric == "ap" else (0.5, 1),
        tips={"set": ("Tập", ""), "user": ("User có", ""), metric: (metric.upper(), ".3f"), "n_reviews": ("Số review", ",.0f"),
              "filter_rate": ("Bị ẩn", ".1%")}))
    old = d[d["user"] == data.USERS[-1]].set_index("set")["ap"]
    new = data.pick(d, user=data.USERS[0], set=data.TEST)
    st.warning(f"**Ở user từ 10 review, kết quả không giữ được:** AP giảm từ {dec(old[data.VAL])} trên Validation xuống "
               f"{dec(old[data.TEST])} trên Test. Nhóm này rất ít tài khoản có review bị ẩn, nên con số trên Validation chủ yếu "
               "dựa vào vài chục tài khoản.")
    st.markdown(f"Chỗ khó nhất vẫn là user mới có 1 review ({num(new['n_reviews'])} review trên Test): AUC chỉ {dec(new['auc'])}.")
    with st.expander("Xem bảng số, gồm cả ngoài NYC"):
        layout.table(s, {"set": "Tập", "user": "User có", "n_reviews": "Số review", "filter_rate": "Bị ẩn", "ap": "AP", "auc": "AUC"},
                     {"n_reviews": num, "filter_rate": pct, "ap": dec, "auc": dec})
    with st.expander("M3–M5 có hơn M2 không khi đổi seed train?"):
        later = ["M2", "M3", "M4", "M5"]
        layout.table(data.load("models_seeds"), {"seed": "Seed", **{m: m for m in later}},
                     dict.fromkeys(later, lambda x: dec(x, 4)))
        st.markdown("AP của LightGBM trên Validation. Không mô hình nào trong M3–M5 hơn M2 một cách ổn định.")


def render() -> None:
    layout.header("Kết quả mô hình", "Ghép năm góc lại có đoán review bị ẩn tốt hơn không, và kết quả có giữ được trên dữ liệu mới không?",
                  "**Có, nhưng gần như toàn bộ phần tăng đến từ văn bản.** Kết quả giữ được trên Test NYC và ngoài NYC. "
                  "Mô hình chính là M2 (hành vi + văn bản), chốt trước khi mở Test.")
    alg = layout.choose("Thuật toán (áp dụng cho phần 1–3)", ["LightGBM", "Logistic Regression"], "algorithm")
    alg = "LightGBM" if alg == "LightGBM" else "LR"
    _stable(alg)
    _contribution(alg)
    _filtering(alg)
    _segments()
    layout.limits("Mô hình học cách bộ lọc quyết định, không học thế nào là review thật hay không thật.",
                  "Chỉ có một lần chia theo thời gian, và hai vùng cùng một nguồn dữ liệu, cùng một bộ lọc.",
                  "Khoảng tin cậy lấy mẫu lại theo user, chưa tính dao động do seed khi train.",
                  "Có nhiều phép so sánh và chưa hiệu chỉnh cho việc đó, nên các chênh lệch vài phần nghìn cần đọc thận trọng.")
