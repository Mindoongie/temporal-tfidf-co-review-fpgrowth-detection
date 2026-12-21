"""P3: tổ hợp thuộc tính nào dẫn tới bị ẩn, nhóm user hay review cùng nhau có bị ẩn nhiều hơn không."""
import pandas as pd
import streamlit as st

from frontend import charts, data, layout
from frontend.text import dec, num, pct, signed, wrap

SORT = {"Tỷ lệ bị ẩn trên Train": "train_confidence", "Tỷ lệ bị ẩn trên Validation": "val_confidence",
        "Số review Validation khớp luật": "val_n"}
SHOWN = 12


def _rules() -> None:
    st.header("Luật dẫn tới \"bị ẩn\"")
    d = data.load("patterns_rules_filtered")
    a, b, c = st.columns([1.2, 1, 1.2])
    lengths = a.pills("Số điều kiện", sorted(d["length"].unique()), selection_mode="multi", default=[1, 2, 3], key="rule_length")
    least = b.select_slider("Khớp ít nhất (review Validation)", [100, 200, 500, 1000, 2000], value=100, format_func=num, key="rule_n")
    sort = c.selectbox("Xếp theo", list(SORT), key="rule_sort")
    d = d[d["length"].isin(lengths) & (d["val_n"] >= least)].sort_values(SORT[sort], ascending=False)
    if d.empty:
        st.warning("Không có luật nào khớp. Hãy chọn thêm số điều kiện hoặc giảm số review tối thiểu.")
        return
    top = d.head(SHOWN).assign(name=lambda x: x["rule"].map(wrap))
    long = pd.concat([top.assign(set=s, rate=top[f"{k}_confidence"], n=top[f"{k}_n"]) for s, k in (("Train", "train"), ("Validation", "val"))])
    st.markdown(f"**{num(len(d))} luật khớp bộ lọc, đang vẽ {len(top)} luật đầu.** Tỷ lệ bị ẩn trong các review khớp luật:")
    layout.chart(charts.dumbbell(long, "name", "rate", "set", {"Train": charts.MUTED, "Validation": charts.HIDDEN},
                                    order=list(top["name"]), domain=(0, 0.5), title="Tỷ lệ bị ẩn", step=52,
                                    tips={"rule": ("Luật", ""), "set": ("Tập", ""), "rate": ("Bị ẩn", ".1%"), "n": ("Số review", ",.0f")}))
    st.markdown("Luật tìm trên Train rồi kiểm lại trên Validation. Hầu hết chấm cam nằm bên trái chấm xám: **hướng của luật giữ được, độ mạnh "
                "thì giảm**.")
    with st.expander("Xem bảng số, gồm mọi luật khớp bộ lọc"):
        layout.table(d, {"rule": "Luật", "train_n": "Train: số review", "train_confidence": "Train: bị ẩn", "val_n": "Validation: số review",
                         "val_confidence": "Validation: bị ẩn", "val_lift": "Validation: lift"},
                     {"train_n": num, "val_n": num, "train_confidence": pct, "val_confidence": pct, "val_lift": lambda x: dec(x, 1)})
        st.caption("Lift là tỷ lệ bị ẩn của luật chia cho tỷ lệ bị ẩn chung.")


def _years() -> None:
    st.header("Luật mạnh lên hay yếu đi theo năm?")
    d = data.load("patterns_rules_by_year")
    every = "mọi review"
    options = [r for r in d["rule"] if r != every]
    rule = st.selectbox("Luật", options, index=options.index("số sao: 1 + user có: 1 review"), key="rule_year")
    years = range(2009, 2015)
    long = pd.DataFrame([{"rule": r["rule"], "year": str(y), "rate": r[f"rate_{y}"], "n": r[f"n_{y}"]}
                         for _, r in d[d["rule"].isin([rule, every])].iterrows() for y in years]).dropna(subset="rate")
    layout.chart(charts.lines(long, "year", "rate", "rule", {rule: charts.HIDDEN, every: charts.MUTED}, title="Tỷ lệ bị ẩn", height=240,
                              tips={"year": ("Năm", ""), "rule": ("Luật", ""), "rate": ("Bị ẩn", ".1%"), "n": ("Số review", ",.0f")}),
                 long, {"rule": "Luật", "year": "Năm", "n": "Số review", "rate": "Bị ẩn"}, {"n": num, "rate": pct})
    st.markdown("Năm 2014 chỉ tính tới 20/07. Các luật có \"1 sao\" yếu dần từ lâu, ngay trong Train. Luật \"user ngày đầu + tới 25 từ + nhà "
                "hàng trên 1.000 review\" thì không yếu đi, nhưng nhóm chỉ nhận ra sau khi xem Validation nên đó mới là gợi ý.")


def _groups() -> None:
    st.header("User hay review cùng nhau có bị ẩn nhiều hơn không?")
    d = data.load("patterns_group_rate_by_activity")
    names = d["user_total"].str.replace("50-inf", "từ 50").str.replace("-", "–") + " review"
    inside = d.assign(user=names, where="trong nhóm", rate=d["rate_in"], n=d["n_in"])
    outside = d.assign(user=names, where="ngoài nhóm", rate=d["rate_out"], n=float("nan"))
    long = pd.concat([inside, outside]).assign(label=lambda x: x["rate"].map(pct) + x["n"].map(lambda n: f"  ·  {num(n)} review" if n == n else ""))
    layout.chart(charts.bars(long, "user", "rate", {"trong nhóm": charts.HIDDEN, "ngoài nhóm": charts.MUTED}, by="where", label="label",
                             order=list(names), x_max=0.2, title="Tỷ lệ bị ẩn, theo tổng số review của user",
                             tips={"user": ("User có", ""), "where": ("", ""), "rate": ("Bị ẩn", ".1%")}),
                 inside, {"user": "User có", "n_in": "Review trong nhóm", "users_in": "User trong nhóm", "rate_in": "Bị ẩn, trong nhóm",
                          "rate_in_lo": "Từ", "rate_in_hi": "Đến", "rate_out": "Bị ẩn, ngoài nhóm"},
                 {"n_in": num, "users_in": num, "rate_in": pct, "rate_in_lo": pct, "rate_in_hi": pct, "rate_out": pct})
    r = data.pick(data.load("patterns_group_rate"), how="nhìn lại cuối Validation", split="cả hai")
    g = data.load("patterns_group_labels").set_index("labels_in_group")["groups"]
    st.markdown(f"So với user **cùng mức hoạt động**, review trong nhóm bị ẩn {pct(r['rate_in'])} ({pct(r['rate_in_lo'])}–"
                f"{pct(r['rate_in_hi'])}), ngoài nhóm chỉ {pct(r['rate_out_same_activity'])}. Nhưng nhóm chỉ phủ {pct(r['coverage'])} số review, "
                f"và {num(g['hiển thị hết'])}/{num(g.sum())} nhóm có mọi review được hiển thị.")


def _model() -> None:
    d = data.load("patterns_models")
    d = d[(d["algorithm"] == "LightGBM") & d["model"].isin(["P1", "P1+P3"])]      # bỏ dòng "luật mạnh nhất", không phải mô hình
    a, b = data.pick(d, model="P1"), data.pick(d, model="P1+P3")
    st.header("Có giúp mô hình không?")
    st.markdown(f"**Chưa thấy, đây là kết quả âm tính.** Ghép P3 vào P1, AP của LightGBM trên Validation đi từ {dec(a['ap'])} lên "
                f"{dec(b['ap'])}, chênh {signed(b['dap'], 4)} ({signed(b['dap_lo'], 4)} đến {signed(b['dap_hi'], 4)}), khoảng này chứa 0. "
                "LightGBM đã tự ghép các thuộc tính với nhau, còn nhóm user thì phủ quá ít review.")


def render() -> None:
    r = data.load("patterns_rules_filtered").sort_values("train_confidence").iloc[-1]
    layout.header("P3. Luật và nhóm", "Tổ hợp thuộc tính nào hay đi với \"bị ẩn\"? Nhóm user hay review cùng nhau có bị ẩn nhiều hơn không?",
                  f"**Review 1 sao của user mới ở nhà hàng ít review bị ẩn nhiều nhất:** {pct(r['train_confidence'])} trên Train "
                  f"({num(r['train_n'])} review), {pct(r['val_confidence'])} trên Validation ({num(r['val_n'])} review). Nhóm user cũng bị ẩn "
                  "nhiều hơn user cùng mức hoạt động, nhưng nhóm rất hiếm.")
    _rules()
    _years()
    _groups()
    _model()
    layout.limits("Luật cho biết review nào hay bị ẩn, không cho biết vì sao.",
                  "Các luật mạnh nhất chồng lên nhau nhiều, nên đọc như vài kiểu lặp lại, không phải hàng trăm phát hiện riêng.",
                  "Mốc chia khoảng của thuộc tính do người chọn. Chia khác đi thì con số từng luật sẽ khác.")
