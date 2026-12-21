"""Tổng quan: câu trả lời ngắn, kết quả chính trên Test NYC, năm phát hiện."""
import streamlit as st

from frontend import charts, data, layout
from frontend.text import dec, num, pct


def _findings() -> dict[str, tuple[str, str]]:
    """Nhánh -> (phát hiện, có giúp mô hình không). Số lấy từ results/."""
    copies = data.pick(data.load("text_duplicate_by_length"), length="trên 50 từ", kind="giống review của user khác")
    words = data.pick(data.load("text_style"), feature="txt_n_words")
    rule = data.load("patterns_rules_filtered").sort_values("train_confidence").iloc[-1]
    burst = data.load("anomaly_burst_rate")
    burst = burst[(burst["split"] == "val") & (burst["criterion"] == "đột biến 7 ngày")]
    inside, outside = (data.pick(burst, group=g)["filter_rate"] for g in ("trong đợt đột biến", "bình thường"))
    models = data.load("anomaly_models")
    best = models.loc[models["kind"] == "không nhãn", "ap"].max()
    found, fooled = (data.pick(data.recovery(p), method="directional_dense") for p in ("confirmation", "five_star_controls"))
    new, old = (data.pick(data.load("behavior_filter_rate"), user=u, sao=1)["mean"] for u in ("1 review", "từ 10 review"))
    return {
        "P1": (f"Độ mới của tài khoản là tín hiệu mạnh nhất. Cùng là review 1 sao, của user mới viết 1 review bị ẩn {pct(new)}, "
               f"của user từ 10 review chỉ {pct(old)} (Train).", "Mốc so sánh"),
        "P2": (f"Review trên 50 từ mà gần trùng review của user khác bị ẩn {pct(copies['mean'])}, nhưng rất hiếm "
               f"({num(copies['size'])} review). Review bị ẩn cũng ngắn hơn: {num(words['mean_filtered'])} so với "
               f"{num(words['mean_shown'])} từ.", "**Có**, ở cả ba tập"),
        "P3": (f"Luật mạnh nhất là \"{rule['rule']}\": bị ẩn {pct(rule['train_confidence'])} trên Train, "
               f"{pct(rule['val_confidence'])} trên Validation.", "Không"),
        "P4": (f"Trong đợt tăng review đột ngột, {pct(inside, 2)} review bị ẩn, ngoài đợt là {pct(outside, 2)} (Validation). "
               f"Phương pháp không dùng nhãn đoán kém: AP cao nhất {dec(best)}.", "Chỉ giúp Logistic Regression một chút"),
        "P5": (f"Tìm lại {found['n_matched']}/{found['n_gt']} nhóm giả lập, nhưng báo nhầm {fooled['control_matched']}/"
               f"{fooled['control_n']} đợt khách bình thường cùng chấm 5 sao.", "Không"),
    }


def render(pages: dict) -> None:
    st.title("Review bị bộ lọc Yelp ẩn khác review bình thường ở điểm nào?")
    st.markdown("Khai phá YelpNYC từ năm góc: hành vi, văn bản, luật kết hợp, đột biến theo thời gian và quan hệ user–nhà hàng.")
    st.info("**Trả lời ngắn:** review bị ẩn chủ yếu là của tài khoản mới và viết ngắn hơn. Ghép văn bản vào hành vi đoán tốt hơn "
            "hẳn. Ba góc còn lại cho phát hiện riêng nhưng không làm mô hình chính tốt hơn một cách ổn định. Mô hình tốt nhất vẫn "
            "chưa đủ để thay bộ lọc.")

    d = data.comparison()
    main, first = (data.pick(d, set=data.TEST, algorithm="LightGBM", model=m) for m in (data.MAIN_MODEL, "M1"))
    point = data.pick(data.operating_points(), set=data.TEST, algorithm="LightGBM", model=data.MAIN_MODEL)
    st.header("Cứ 100 review trên Test NYC thì bao nhiêu review bị ẩn?")
    left, right = st.columns(2, gap="large")
    colors, names = (charts.HIDDEN, charts.SHOWN), ("bị ẩn", "được hiển thị")
    with left:
        layout.dots(point["precision@500"], "khi lấy 500 review mô hình nghi nhất", colors, names)
    with right:
        layout.dots(main["filter_rate"], "khi lấy ngẫu nhiên", colors, names)
    layout.legend(colors, names)
    st.markdown(f"Trên cả tập, mô hình hành vi + văn bản đạt **AP {dec(main['ap'])}**, chỉ dùng hành vi đạt {dec(first['ap'])}, đoán bừa đạt "
                f"{dec(main['filter_rate'])}. AP đo việc xếp review bị ẩn lên đầu danh sách, càng cao càng tốt.")
    st.caption(f"Dữ liệu: {num(data.N_REVIEWS)} review của {data.N_RESTAURANTS} nhà hàng ở New York, từ 10/2004 đến 01/2015.")

    st.header("Mỗi góc tìm được gì")
    widths = [1.4, 5, 1.6]
    st.columns(widths)[2].markdown("**Giúp mô hình không?**")
    for branch, (finding, helps) in _findings().items():
        left, mid, right = st.columns(widths, vertical_alignment="center")
        left.page_link(pages[branch])
        mid.markdown(finding)
        right.markdown(helps)

    st.header("Dữ liệu chia theo thời gian")
    rate = d.drop_duplicates("set").set_index("set")["filter_rate"].to_dict()
    train = data.load("anomaly_burst_rate")
    train = train[(train["split"] == "train") & (train["criterion"] == "đột biến 7 ngày")]
    rate["Train"] = train["n_filtered"].sum() / train["n_reviews"].sum()
    t = data.SPLITS.assign(**{"Số review": data.SPLITS["Số review"].map(num), "Bị ẩn": data.SPLITS["Tập"].map(rate).map(pct)})
    st.table(t.set_index("Tập"))
