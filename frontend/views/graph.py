"""P5: tìm lại nhóm cấu kết giả lập từ quan hệ user–nhà hàng."""
import streamlit as st

from frontend import charts, data, layout
from frontend.text import day, dec, num, pct, signed

CHOSEN = "directional_dense"
METHODS = {CHOSEN: "P5: theo sao + lọc mật độ", "directional": "P5: theo sao", "graph_dense": "Đồ thị + lọc mật độ", "graph": "Đồ thị",
           "lcm": "Tập phổ biến (LCM)", "p3_official": "Cách tìm nhóm của P3"}
CONTROLS = {"Chấm sao bình thường": "confirmation", "Cùng chấm 5 sao": "five_star_controls"}
SCENARIOS = {"Chấm sao bình thường": "normal", "Cùng chấm 5 sao": "five_star", "Cùng chấm 5 sao, kéo dài": "long_five_star"}
RANKING = {"baseline": "P5: giữ mọi nhóm", "recurring": "Có thành viên quay lại", "popularity": "Cosine",
           "null_score": "Đồ thị ngẫu nhiên", "combined": "Điểm kết hợp"}


def _recovery() -> None:
    st.header("Cách nào tìm lại nhóm giả lập tốt hơn?")
    control = layout.choose("Khách bình thường trong thí nghiệm", list(CONTROLS), "graph_control")
    d = data.recovery(CONTROLS[control])
    d = d[d["method"].isin(METHODS)]
    d = d.assign(name=d["method"].map(METHODS), kind=(d["method"] == CHOSEN).map({True: "chọn", False: "khác"}),
                 found=d["n_matched"] / d["n_gt"], fooled=d["control_matched"] / d["control_n"],
                 found_label=d["n_matched"].map(num) + "/" + d["n_gt"].map(num),
                 fooled_label=d["control_matched"].map(num) + "/" + d["control_n"].map(num))
    colors = {"chọn": charts.MODEL, "khác": charts.MUTED}
    for col, (x, title, note) in zip(st.columns(2, gap="large"), [
            ("found", "Nhóm giả lập tìm lại được", "càng dài càng tốt"), ("fooled", "Đợt khách bình thường bị báo nhầm", "càng ngắn càng tốt")]):
        with col:
            st.markdown(f"**{title}** ({note})")
            layout.chart(charts.bars(d, "name", x, colors, by="kind", label=f"{x}_label", order=list(METHODS.values()), x_max=1.2, ticks=[0, 0.25, 0.5, 0.75, 1],
                                        legend=False, tips={"name": ("Cách tìm", ""), x: ("Tỷ lệ", ".1%"), "n_candidates": ("Số nhóm báo ra", ",.0f")}))
    with st.expander("Xem bảng số"):
        layout.table(d, {"name": "Cách tìm", "n_matched": "Tìm lại", "n_gt": "Nhóm giả lập", "n_candidates": "Số nhóm báo ra",
                         "control_matched": "Báo nhầm", "control_n": "Đợt bình thường"},
                     dict.fromkeys(["n_matched", "n_gt", "n_candidates", "control_matched", "control_n"], num))
    st.markdown("Mỗi lần thử bơm 8 nhóm giả lập và 2 đợt khách bình thường vào dữ liệu, lặp lại 8 lần. Tính là tìm lại khi trùng từ 80% thành "
                "viên. **Khi khách bình thường cùng chấm 5 sao, P5 mất lợi thế:** cấu trúc quan hệ và số sao chưa đủ để biết động cơ của họ.")


def _ranking() -> None:
    st.header("Nên xem nhóm nào trước?")
    s = layout.choose("Khách bình thường trong thí nghiệm", list(SCENARIOS), "graph_scenario")
    d = data.load("graph_ranking_summary")
    d = d[d["scenario"] == SCENARIOS[s]].set_index("method").loc[list(RANKING)].reset_index()
    d = d.assign(name=d["method"].map(RANKING), wrong=d["false_alarms"].map(num) + "/" + d["controls"].map(num))
    layout.table(d, {"name": "Cách chấm điểm", "candidates": "Số nhóm phải xem", "precision": "Đúng trong số đó", "recall": "Tìm lại được",
                     "f1": "F1", "wrong": "Báo nhầm khách bình thường"},
                 {"candidates": num, "precision": pct, "recall": pct, "f1": pct})
    a, b = data.pick(d, method="baseline"), data.pick(d, method="combined")
    st.markdown(f"Điểm kết hợp giảm số nhóm phải xem từ {num(a['candidates'])} xuống {num(b['candidates'])} và tăng tỷ lệ đúng từ "
                f"{pct(a['precision'])} lên {pct(b['precision'])}, đổi lại bỏ sót thêm {num(a['matched'] - b['matched'])} nhóm.")


def _alerts() -> None:
    st.header("Trên dữ liệu thật thì sao?")
    d = data.alerts().assign(again=lambda x: x["recurring"].map({True: "có", False: ""}))
    c = data.pick(data.load("graph_recovery_coverage"), method=CHOSEN)
    st.markdown(f"Trên Validation gốc, P5 chỉ ra {len(d)} nhóm, phủ {num(c['covered'])} trong {num(c['total'])} review "
                f"({pct(c['covered'] / c['total'], 2)}). **Đây chỉ là trường hợp nên xem, không có bằng chứng bơm review.**")
    layout.table(d, {"snapshot_id": "Tuần (tới Chủ nhật)", "size": "Số user", "n_products": "Số nhà hàng", "product_id": "Mã nhà hàng", "density": "Mật độ",
                     "again": "Có thành viên quay lại"}, {"density": lambda x: pct(x, 0), "snapshot_id": day})


def render() -> None:
    normal, five = (data.pick(data.recovery(p), method=CHOSEN) for p in CONTROLS.values())
    p3 = data.pick(data.recovery("confirmation"), method="p3_official")
    layout.header("P5. Quan hệ user–nhà hàng", "Nhìn ai review cùng ai, có tìm lại được các nhóm cấu kết giả lập không? Có báo nhầm khách bình "
                  "thường không?",
                  f"**Tìm lại {normal['n_matched']}/{normal['n_gt']} nhóm giả lập, cách của P3 được {p3['n_matched']}/{p3['n_gt']}.** Báo nhầm "
                  f"{normal['control_matched']}/{normal['control_n']} đợt khách bình thường, nhưng tăng lên {five['control_matched']}/"
                  f"{five['control_n']} khi họ cùng chấm 5 sao.")
    _recovery()
    _ranking()
    _alerts()
    d = data.load("models_comparison")
    m = data.pick(d, algorithm="LightGBM", model="P1+P5")
    st.header("Có giúp mô hình không?")
    st.markdown(f"**Không.** Thêm P5 vào P1, AP của LightGBM trên Validation là {dec(m['ap'])}, chênh {signed(m['dap'], 4)} và khoảng tin cậy chứa 0. "
                "Việc tìm nhóm là kết quả riêng, không đo bằng AP.")
    layout.limits("Nhóm giả lập do người làm đề tài tự tạo, nên kết quả phụ thuộc cách tạo. Các lần thử dùng chung nền YelpNYC.",
                  "Dễ bỏ qua đợt bơm chỉ nhắm một nhà hàng, hoặc chấm lẫn nhiều mức sao.",
                  "Số đợt khách bình thường trong thí nghiệm còn ít.")
