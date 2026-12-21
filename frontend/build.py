"""Xuất các bảng trong results/ mà giao diện cần ra web/data.js. Chạy lại khi results/ đổi: `python frontend/build.py`.

Chỉ chép và gộp số đã có, không tính lại kết quả. Câu chữ trên trang lấy số từ file này, không gõ tay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from frontend import data  # noqa: E402

OUT = HERE / "web" / "data.js"
STYLE = ["txt_n_words", "txt_n_sentences", "txt_exclaim_per_sentence", "txt_upper_ratio", "txt_first_singular_ratio"]
UNSUPERVISED = {"LightGBM đủ P1": "Hành vi (P1), có học từ nhãn",
                "không nhãn: Isolation Forest (tmp_prd_*)": "Isolation Forest, nhịp của nhà hàng",
                "không nhãn: đột biến nhà hàng z 7 ngày": "Điểm đột biến 7 ngày",
                "không nhãn: đột biến nhà hàng z 30 ngày": "Điểm đột biến 30 ngày",
                "không nhãn: Isolation Forest (tmp_*)": "Isolation Forest, cả user",
                "không nhãn: LOF (tmp_*)": "LOF, cả user"}
RECOVERY = {"normal": "confirmation", "five": "five_star_controls"}


def rows(df: pd.DataFrame, cols: str | None = None) -> list[dict]:
    """Bảng thành danh sách dòng; ô trống thành null, số giữ 6 chữ số có nghĩa."""
    d = df[cols.split()] if cols else df
    clean = lambda v: None if pd.isna(v) else float(f"{v:.6g}") if isinstance(v, float) else v      # noqa: E731
    return [{k: clean(v) for k, v in r.items()} for r in d.astype(object).to_dict("records")]


def contributions() -> list[dict]:
    """Mức chênh AP của mọi phép thử. Phép "P1 + từng nhánh" mượn M2, "P1+P2 + từng nhánh" mượn M3, vì đó là cùng một mô hình."""
    ladder = data.comparison()
    ladder = ladder[ladder["model"] != "M1"].assign(test="ladder", branch=lambda d: d["model"].str.replace("M", "P"))
    d = data.load("models_comparison").assign(set=data.VAL)
    drop = d[d["test"] == "bỏ từng nhánh"].assign(test="drop", branch=lambda x: x["model"].str[-2:])
    on = [pd.concat([d[d["test"] == f"{base} + từng nhánh"], d[d["model"] == same]]).assign(test=key, branch=lambda x: x["features"].str[-2:])
          for base, same, key in (("P1", "M2", "onP1"), ("P1+P2", "M3", "onP12"))]
    return rows(pd.concat([ladder, drop, *on]).sort_values(["test", "set", "algorithm", "branch"]),
                "test set algorithm branch dap dap_lo dap_hi")


def collect() -> dict:
    burst = data.load("anomaly_burst_rate")
    burst = burst[burst["criterion"] == "đột biến 7 ngày"]
    train = burst[burst["split"] == "train"]
    rate = data.comparison().drop_duplicates("set").set_index("set")["filter_rate"].to_dict()
    rate["Train"] = train["n_filtered"].sum() / train["n_reviews"].sum()
    splits = data.SPLITS.set_axis(["set", "time", "n", "use"], axis=1)
    text = data.load("text_models")
    seg = data.load("text_segments")
    beh = data.load("behavior_models").set_index("model")
    group = data.load("patterns_group_rate")
    unsup = data.load("anomaly_models").set_index("model").loc[list(UNSUPERVISED)].reset_index()
    z = data.load("anomaly_burst_thresholds")
    p3 = data.load("patterns_models")
    return {
        "reviews": data.N_REVIEWS, "restaurants": data.N_RESTAURANTS,
        "splits": rows(splits.assign(rate=splits["set"].map(rate))),
        "filterRate": rows(data.load("behavior_filter_rate")),
        "userLabels": rows(data.load("behavior_label_by_user")),
        "behaviorModel": rows(beh.loc[["LightGBM đủ P1", "luật: user ít review hơn"]].reset_index(), "model ap filter_rate"),
        "importance": rows(data.load("behavior_importance"), "meaning ap_drop gain lr_coef"),
        "behaviorSegments": rows(data.load("behavior_segments")),
        "drift": rows(data.load("behavior_drift")),
        "textModels": rows(text[text["model"].isin(["P1", "P2", "P1+P2"]) & (text["algorithm"] == "LightGBM")]),
        "textSegments": rows(seg[seg["by"] == "số review của user"].rename(columns={"ap_P1+P2": "ap_both"}), "group n_reviews filter_rate ap_P1 ap_P2 ap_both"),
        "duplicateRate": rows(data.load("text_duplicate_rate")),
        "duplicateLength": rows(data.load("text_duplicate_by_length")),
        "terms": rows(data.load("text_terms")),
        "style": rows(data.load("text_style").set_index("feature").loc[STYLE], "meaning mean_shown mean_filtered auc_val"),
        "errors": rows(data.load("text_errors")),
        "rules": rows(data.load("patterns_rules_filtered"), "rule train_n val_n train_confidence val_confidence val_conf_lo val_conf_hi"),
        "rulesByYear": rows(data.load("patterns_rules_by_year")),
        "groupActivity": rows(data.load("patterns_group_rate_by_activity")),
        "groupRate": rows(group[(group["how"] == "nhìn lại cuối Validation") & (group["split"] == "cả hai")]),
        "groupLabels": rows(data.load("patterns_group_labels"), "labels_in_group groups"),
        "patternsModel": rows(p3[(p3["algorithm"] == "LightGBM") & p3["model"].isin(["P1", "P1+P3"])], "model ap dap dap_lo dap_hi"),
        "burst": rows(burst, "split group n_reviews filter_rate"),
        "burstByUser": rows(data.load("anomaly_burst_by_user")),
        "burstThresholds": rows(z.assign(window=z["window"].str.split(" ").str[0])),
        "episodes": rows(data.load("anomaly_burst_episodes").astype({"product_id": str}),
                         "product_id split start_week end_week n_reviews n_filtered filter_rate single_review_user_share max_burst_z_7d"),
        "unsupervised": rows(unsup.assign(name=unsup["model"].map(UNSUPERVISED)), "name ap ap_lo ap_hi auc filter_rate"),
        "recovery": {key: rows(data.recovery(phase)) for key, phase in RECOVERY.items()},
        "ranking": rows(data.load("graph_ranking_summary"), "method scenario matched candidates groups false_alarms controls precision recall"),
        "alerts": rows(data.alerts()),
        "alertCoverage": rows(data.load("graph_recovery_coverage").query("method == 'directional_dense'"), "covered total"),
        "comparison": rows(data.comparison()),
        "contributions": contributions(),
        "operating": rows(data.operating_points()[lambda d: d["model"] == data.MAIN_MODEL]),
        "segments": rows(data.segments()[lambda d: d["model"] == data.MAIN_MODEL]),
        "seeds": rows(data.load("models_seeds")),
    }


def content() -> str:
    body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in collect().items())
    return f"// Tạo bởi frontend/build.py từ results/. Không sửa tay.\nwindow.DATA = {{\n{body}\n}};\n"


if __name__ == "__main__":
    OUT.write_text(content(), encoding="utf-8", newline="\n")
    print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} KB")
