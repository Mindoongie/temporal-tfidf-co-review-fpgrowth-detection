"""Bước 4 của P1: chỉ với hành vi và số sao, đoán được bộ lọc Yelp tới đâu? Ghi bảng vào results/behavior_*.csv.

Train trên Train, chấm trên Validation, không đọc nhãn Test. Cần feat_behavior.parquet (scripts/make_features.py).
Tham số mô hình lấy mặc định trong src/eval/baseline.py, không dò trên Validation.
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.behavior.behavior_features import FEATURES
from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels, load_reviews
from src.eval.baseline import feature_importance, predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare, compute_all_metrics

OUT = PROJECT_ROOT / "results"
SEGMENTS = [0, 1, 2, 9, np.inf]
SEGMENT_NAMES = ["1 review", "2 review", "3-9 review", "từ 10 review"]


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"behavior_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(f"\n== {name}\n{df.round(4).to_string(index=False)}")


def main() -> None:
    d = load_labels().merge(pd.read_parquet(INTERIM / "yelpnyc" / "feat_behavior.parquet"), on="review_id",
                            validate="1:1")
    d = d.merge(load_reviews()[["review_id", "user_id", "snapshot_id"]], on="review_id", validate="1:1")
    d["label"] = d["label"].astype(int)
    tr, va = d[d["split"] == "train"], d[d["split"] == "val"].reset_index(drop=True)
    y, cols = va["label"].to_numpy(), list(FEATURES)

    # 1. Tỷ lệ bị lọc theo số sao và độ "mới" của user, chỉ trên Train
    seg = lambda x: pd.cut(x["beh_n_reviews"], SEGMENTS, labels=SEGMENT_NAMES)
    t = tr.groupby([seg(tr).rename("user"), tr["raw_rating"].astype(int).rename("sao")], observed=True)["label"]
    save(t.agg(["size", "mean"]).reset_index(), "filter_rate")

    # 2. Mô hình: cả bộ, từng nhóm cột, và một luật đơn giản để đối chiếu
    groups = {"số sao": [c for c in cols if c.startswith("raw_")], "user": [c for c in cols if c.startswith("beh_")],
              "nhà hàng": [c for c in cols if c.startswith("prd_")]}
    score = {"luật: user ít review hơn": -va["beh_n_reviews"].to_numpy(float)}
    for g, cs in groups.items():
        score[f"LightGBM chỉ {g}"] = predict_baseline(train_baseline(tr[cs], tr["label"]), va)
    for g in groups:
        cs = [c for h, v in groups.items() if h != g for c in v]
        score[f"LightGBM bỏ {g}"] = predict_baseline(train_baseline(tr[cs], tr["label"]), va)
    lr = train_baseline(tr[cols], tr["label"], "logistic_regression")
    gb = train_baseline(tr[cols], tr["label"], "lightgbm")
    score["LR đủ P1"], score["LightGBM đủ P1"] = predict_baseline(lr, va), predict_baseline(gb, va)
    m = bootstrap_compare(y, score, groups=va["user_id"], baseline="LightGBM đủ P1")
    save(m.assign(filter_rate=y.mean()), "models")
    op = [{"model": k} | compute_all_metrics(y, score[k], k_values=[500, 1000, 5000], tune_threshold=True)
          for k in ("LR đủ P1", "LightGBM đủ P1")]
    save(pd.DataFrame(op)[["model", "best_threshold", "f1_at_best_threshold", "precision_at_best_threshold",
                           "recall_at_best_threshold", "precision@500", "precision@1000", "precision@5000"]],
         "operating_point")

    # 3. Độ quan trọng: mức AP giảm khi xáo một cột trên Validation (trung bình 5 lần), gain, hệ số LR
    base, rng, drop = average_precision_score(y, score["LightGBM đủ P1"]), np.random.default_rng(42), {}
    for c in cols:
        aps = [average_precision_score(y, predict_baseline(gb, va.assign(**{c: rng.permutation(va[c].to_numpy())})))
               for _ in range(5)]
        drop[c] = base - np.mean(aps)
    imp = pd.DataFrame({"feature": cols, "meaning": [FEATURES[c] for c in cols]})
    imp["ap_drop"], imp["gain"] = imp["feature"].map(drop), imp["feature"].map(feature_importance(gb))
    imp["lr_coef"] = imp["feature"].map(feature_importance(lr))
    save(imp.sort_values("ap_drop", ascending=False), "importance")

    # 4. User mới và cũ: cùng một mô hình, chấm riêng từng nhóm
    rows, s = [], score["LightGBM đủ P1"]
    for name, g in va.groupby(seg(va), observed=True).groups.items():
        ci = bootstrap_compare(y[g], {"P1": s[g]}, groups=va.loc[g, "user_id"]).iloc[0]
        rows.append({"user": name, "n_reviews": len(g), "filtered_users": va.loc[g[y[g] == 1], "user_id"].nunique(),
                     "share_of_filtered": y[g].sum() / y.sum(), "filter_rate": y[g].mean()}
                    | ci[["ap", "ap_lo", "ap_hi", "auc", "auc_lo", "auc_hi"]].to_dict())
    r = pd.DataFrame(rows)
    save(r.assign(ap_over_rate=r["ap"] / r["filter_rate"]), "segments")

    # 5. Bộ lọc phán theo tài khoản hay theo review? Xem nhãn của các review cùng một user có giống nhau không
    u = d.groupby("user_id")["label"].agg(["size", "mean"])
    u = u[u["size"] >= 2]
    kind = np.select([u["mean"] == 0, u["mean"] == 1], ["mọi review hiển thị", "mọi review bị lọc"], "lẫn lộn")
    g = u.groupby(kind)["size"].agg(users="size", reviews="sum").reset_index(names="labels_of_user")
    save(g.assign(share_users=g["users"] / g["users"].sum()), "label_by_user")

    # 6. Mô hình có yếu dần theo thời gian không? Train tới một mốc, chấm từng quý sau đó (chỉ Train + Validation)
    quarter, rows = pd.to_datetime(d["snapshot_id"]).dt.to_period("Q").astype(str), []
    for cut in ("2012-01-01", "2013-01-01", "2014-01-01"):
        past = d["snapshot_id"] < cut
        m = train_baseline(d.loc[past, cols], d.loc[past, "label"])
        p = pd.Series(predict_baseline(m, d[~past]), index=d.index[~past])
        for q, g in d[~past].groupby(quarter[~past]):
            rows.append({"train_before": cut, "quarter": q, "n_reviews": len(g), "filter_rate": g["label"].mean(),
                         "ap": average_precision_score(g["label"], p[g.index]),
                         "auc": roc_auc_score(g["label"], p[g.index])})
    save(pd.DataFrame(rows), "drift")

    (PROJECT_ROOT / "outputs").mkdir(exist_ok=True)
    va[["review_id"]].assign(lr=score["LR đủ P1"], lightgbm=s).to_parquet(
        PROJECT_ROOT / "outputs" / "val_scores_behavior.parquet", index=False)


if __name__ == "__main__":
    main()
