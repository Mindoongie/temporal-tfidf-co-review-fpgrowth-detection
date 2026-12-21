"""Bước 4 của P4: các đợt tăng review đột ngột có chứa nhiều review bị lọc không?
Phương pháp không nhãn bắt được bao nhiêu so với P1?

Train/fit chỉ trên Train, chấm trên Validation, KHÔNG đọc nhãn Test.
Cần chạy trước:
    python scripts/make_features.py behavior
    python scripts/make_features.py anomaly
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.anomaly import ANOMALY_SCORE_FEATURES, FEATURES, TEMPORAL_FEATURES
from src.anomaly.novelty import score_novelty, train_novelty_detector
from src.behavior.behavior_features import FEATURES as BEH_FEATURES
from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels, load_reviews
from src.eval.baseline import feature_importance, predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare, compute_all_metrics

OUT = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
USER_BINS = [0, 1, 2, 9, np.inf]
USER_LABELS = ["1 review", "2 review", "3-9 review", "từ 10 review"]
Z_BINS = [-np.inf, -0.5, 0.5, 1.5, 2.5, 4.0, np.inf]
Z_LABELS = ["< -0,5", "-0,5 đến 0,5", "0,5 đến 1,5", "1,5 đến 2,5", "2,5 đến 4,0", "≥ 4,0"]


def save_csv(df: pd.DataFrame, name: str, show: bool = True) -> None:
    OUT.mkdir(exist_ok=True)
    path = OUT / f"anomaly_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.4f")
    if show:
        print(f"\n== {name}\n{df.round(4).to_string(index=False)}", flush=True)


def cluster_rate_ci(y: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Tỷ lệ dương và khoảng tin cậy 95% bootstrap theo cụm (`user_id`)."""
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return float("nan"), float("nan"), float("nan")
    rate = float(y.mean())
    codes = pd.factorize(np.asarray(groups))[0]
    g_n = int(codes.max()) + 1
    if g_n < 2:
        return rate, rate, rate
    g_pos = np.bincount(codes, weights=y, minlength=g_n)
    g_tot = np.bincount(codes, minlength=g_n).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g_n, size=(n_boot, g_n))
    boot = g_pos[idx].sum(axis=1) / np.maximum(g_tot[idx].sum(axis=1), 1.0)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return rate, float(lo), float(hi)


def analyze_bursts(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = d.copy()
    d["any_burst"] = ((d["tmp_prd_is_burst_7d"] == 1) | (d["tmp_prd_is_burst_30d"] == 1)).astype(int)
    d["user_seg"] = pd.cut(d["beh_n_reviews"], USER_BINS, labels=USER_LABELS)

    # 1. Tỷ lệ bị lọc trong/ngoài đột biến và theo các mức điểm z trên Train & Validation
    rows = []
    for sp_name, g_sp in (("train", d[d["split"] == "train"]), ("val", d[d["split"] == "val"])):
        base = float(g_sp["label"].mean())
        for kind_col, kind_label in (
            ("tmp_prd_is_burst_7d", "đột biến 7 ngày"),
            ("tmp_prd_is_burst_30d", "đột biến 30 ngày"),
            ("any_burst", "bất kỳ đột biến (7 hoặc 30 ngày)"),
        ):
            for flag, lbl in ((0, "bình thường"), (1, "trong đợt đột biến")):
                sub = g_sp[g_sp[kind_col] == flag]
                rate, lo, hi = cluster_rate_ci(sub["label"].to_numpy(), sub["user_id"].to_numpy())
                rows.append(
                    {
                        "split": sp_name,
                        "criterion": kind_label,
                        "group": lbl,
                        "n_reviews": len(sub),
                        "share_reviews": len(sub) / len(g_sp),
                        "n_filtered": int(sub["label"].sum()),
                        "filter_rate": rate,
                        "rate_lo": lo,
                        "rate_hi": hi,
                        "lift": rate / base if base > 0 else np.nan,
                    }
                )
        for z_col, z_title in (("tmp_prd_burst_z_7d", "z đột biến 7 ngày"), ("tmp_prd_burst_z_30d", "z đột biến 30 ngày")):
            bins = pd.cut(g_sp[z_col], Z_BINS, labels=Z_LABELS).astype(object)
            bins = bins.where(g_sp[z_col].notna(), "thiếu lịch sử nền")
            order = Z_LABELS + ["thiếu lịch sử nền"]
            for grp_name in order:
                sub = g_sp[bins == grp_name]
                if sub.empty:
                    continue
                rate, lo, hi = cluster_rate_ci(sub["label"].to_numpy(), sub["user_id"].to_numpy())
                rows.append(
                    {
                        "split": sp_name,
                        "criterion": z_title,
                        "group": grp_name,
                        "n_reviews": len(sub),
                        "share_reviews": len(sub) / len(g_sp),
                        "n_filtered": int(sub["label"].sum()),
                        "filter_rate": rate,
                        "rate_lo": lo,
                        "rate_hi": hi,
                        "lift": rate / base if base > 0 else np.nan,
                    }
                )
    burst_rate_df = pd.DataFrame(rows)
    save_csv(burst_rate_df, "burst_rate")

    # 2. Tách theo số sao review & chiều dịch chuyển số sao nhà hàng trong đợt đột biến 30 ngày
    r_grp = np.select([d["raw_rating"] == 1, d["raw_rating"] == 5], ["1 sao", "5 sao"], "2-4 sao")
    s_grp = np.select(
        [
            d["tmp_prd_rating_shift_30d"].isna(),
            d["tmp_prd_rating_shift_30d"] < -0.3,
            d["tmp_prd_rating_shift_30d"] > 0.3,
        ],
        ["không đủ lịch sử", "giảm sao (< -0,3)", "tăng sao (> +0,3)"],
        "ổn định (-0,3 đến +0,3)",
    )
    rating_rows = []
    for by_name, by_series, order in (
        ("số sao review", pd.Series(r_grp, index=d.index), ["1 sao", "2-4 sao", "5 sao"]),
        (
            "dịch chuyển sao 30 ngày của nhà hàng",
            pd.Series(s_grp, index=d.index),
            ["giảm sao (< -0,3)", "ổn định (-0,3 đến +0,3)", "tăng sao (> +0,3)", "không đủ lịch sử"],
        ),
    ):
        for g_name in order:
            for flag, lbl in ((0, "bình thường"), (1, "trong đợt đột biến")):
                sub = d[(by_series == g_name) & (d["any_burst"] == flag)]
                if sub.empty:
                    continue
                rate, lo, hi = cluster_rate_ci(sub["label"].to_numpy(), sub["user_id"].to_numpy())
                rating_rows.append(
                    {
                        "by": by_name,
                        "group": g_name,
                        "burst": lbl,
                        "n_reviews": len(sub),
                        "n_filtered": int(sub["label"].sum()),
                        "filter_rate": rate,
                        "rate_lo": lo,
                        "rate_hi": hi,
                    }
                )
    save_csv(pd.DataFrame(rating_rows), "burst_by_rating")

    # 3. Kiểm soát số review của user (yếu tố nhiễu mạnh nhất từ P1)
    user_rows = []
    for seg_name in USER_LABELS:
        seg_df = d[d["user_seg"] == seg_name]
        seg_base = float(seg_df["label"].mean())
        for flag, lbl in ((0, "bình thường"), (1, "trong đợt đột biến")):
            sub = seg_df[seg_df["any_burst"] == flag]
            if sub.empty:
                continue
            rate, lo, hi = cluster_rate_ci(sub["label"].to_numpy(), sub["user_id"].to_numpy())
            user_rows.append(
                {
                    "user": seg_name,
                    "burst": lbl,
                    "n_reviews": len(sub),
                    "n_filtered": int(sub["label"].sum()),
                    "filter_rate": rate,
                    "rate_lo": lo,
                    "rate_hi": hi,
                    "lift_in_segment": rate / seg_base if seg_base > 0 else np.nan,
                }
            )
    burst_user_df = pd.DataFrame(user_rows)
    save_csv(burst_user_df, "burst_by_user")

    # 4. Độ nhạy theo ngưỡng z-score đột biến
    th_rows = []
    for sp_name, g_sp in (("train", d[d["split"] == "train"]), ("val", d[d["split"] == "val"])):
        base = float(g_sp["label"].mean())
        for z_th in (2.0, 2.5, 3.0, 4.0):
            m7 = (
                (g_sp["tmp_prd_cnt_7d"] >= 3)
                & (g_sp["tmp_prd_burst_z_7d"] >= z_th)
                & (g_sp["tmp_prd_burst_ratio_7d"] >= 2.0)
            )
            m30 = (
                (g_sp["tmp_prd_cnt_30d"] >= 5)
                & (g_sp["tmp_prd_burst_z_30d"] >= z_th)
                & (g_sp["tmp_prd_burst_ratio_30d"] >= 1.8)
            )
            for label_w, mask in (("7 ngày (cnt>=3, ratio>=2.0)", m7), ("30 ngày (cnt>=5, ratio>=1.8)", m30)):
                sub = g_sp[mask]
                rate = float(sub["label"].mean()) if len(sub) else np.nan
                # Nhà hàng góp nhiều review bị lọc nhất: kết quả có dựa vào một nơi duy nhất không?
                by_prd = sub.groupby("product_id")["label"].sum()
                rest = sub[sub["product_id"] != by_prd.idxmax()] if len(sub) else sub
                th_rows.append(
                    {
                        "split": sp_name,
                        "window": label_w,
                        "z_threshold": z_th,
                        "n_reviews": len(sub),
                        "pct_reviews": 100.0 * len(sub) / len(g_sp),
                        "n_filtered": int(sub["label"].sum()) if len(sub) else 0,
                        "filter_rate": rate,
                        "lift": rate / base if len(sub) and base > 0 else np.nan,
                        "n_restaurants": len(by_prd),
                        "top_restaurant": by_prd.idxmax() if len(sub) else "",
                        "top_n_filtered": int(by_prd.max()) if len(sub) else 0,
                        "filter_rate_without_top": float(rest["label"].mean()) if len(rest) else np.nan,
                    }
                )
    save_csv(pd.DataFrame(th_rows), "burst_thresholds")

    # 5. Top 20 đợt đột biến liên tiếp lớn nhất (Train + Validation, không in văn bản gốc)
    pw = (
        d.groupby(["product_id", "snapshot_id"], sort=True, as_index=False)
        .agg(
            split=("split", "first"),
            n_reviews=("label", "size"),
            n_filtered=("label", "sum"),
            is_burst=("any_burst", "max"),
            max_z30=("tmp_prd_burst_z_30d", "max"),
            max_ratio30=("tmp_prd_burst_ratio_30d", "max"),
            max_z7=("tmp_prd_burst_z_7d", "max"),
            mean_rating=("raw_rating", "mean"),
            rating_shift_30d=("tmp_prd_rating_shift_30d", "first"),
            single_review_user_share=("beh_is_single", "mean"),
        )
    )
    pw["week_dt"] = pd.to_datetime(pw["snapshot_id"])
    b_pw = pw[pw["is_burst"] == 1].sort_values(["product_id", "week_dt"]).reset_index(drop=True)
    if b_pw.empty:
        episodes = pd.DataFrame()
    else:
        gap = b_pw.groupby("product_id")["week_dt"].diff().dt.days
        new_ep = ((b_pw["product_id"] != b_pw["product_id"].shift(1)).fillna(True) | (gap > 14).fillna(False)).astype(np.int64)
        b_pw["ep_id"] = new_ep.cumsum()
        episodes = (
            b_pw.groupby("ep_id", as_index=False)
            .agg(
                product_id=("product_id", "first"),
                split=("split", lambda s: "+".join(sorted(set(s)))),
                start_week=("snapshot_id", "min"),
                end_week=("snapshot_id", "max"),
                n_weeks=("snapshot_id", "nunique"),
                n_reviews=("n_reviews", "sum"),
                n_filtered=("n_filtered", "sum"),
                max_burst_z_30d=("max_z30", "max"),
                max_burst_ratio_30d=("max_ratio30", "max"),
                max_burst_z_7d=("max_z7", "max"),
                mean_rating=("mean_rating", "mean"),
                rating_shift_30d=("rating_shift_30d", "mean"),
                single_review_user_share=("single_review_user_share", "mean"),
            )
        )
        episodes["filter_rate"] = episodes["n_filtered"] / episodes["n_reviews"]
        episodes = episodes.sort_values("n_reviews", ascending=False).head(20).drop(columns="ep_id")
    save_csv(episodes, "burst_episodes")
    return burst_rate_df, burst_user_df, episodes


def analyze_models(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    tr = d[d["split"] == "train"].reset_index(drop=True)
    va = d[d["split"] == "val"].reset_index(drop=True)
    y = va["label"].to_numpy(dtype=int)

    beh_cols = list(BEH_FEATURES)
    p4_cols = list(FEATURES)
    prd_cols = [c for c in TEMPORAL_FEATURES if c.startswith("tmp_prd_")]
    usr_cols = [c for c in TEMPORAL_FEATURES if c.startswith("tmp_usr_")]
    ano_cols = list(ANOMALY_SCORE_FEATURES)

    # 1. Các phương pháp KHÔNG NHÃN
    scores: dict[str, np.ndarray] = {
        "không nhãn: đột biến nhà hàng z 7 ngày": va["tmp_prd_burst_z_7d"].fillna(0.0).to_numpy(float),
        "không nhãn: đột biến nhà hàng z 30 ngày": va["tmp_prd_burst_z_30d"].fillna(0.0).to_numpy(float),
        "không nhãn: đột biến tương đối 30 ngày": va["tmp_prd_rel_burst_30d"].fillna(1.0).to_numpy(float),
        "không nhãn: tỷ trọng nhà hàng 30 ngày": va["tmp_prd_share_30d"].to_numpy(float),
        "không nhãn: số review user trong tuần": va["tmp_usr_cnt_7d"].to_numpy(float),
        "không nhãn: Isolation Forest (tmp_*)": va["ano_iforest_score"].to_numpy(float),
        "không nhãn: Isolation Forest (tmp_prd_*)": va["ano_iforest_burst"].to_numpy(float),
        "không nhãn: LOF (tmp_*)": va["ano_lof_score"].to_numpy(float),
        "không nhãn: kết hợp IF+LOF (tmp_*)": va["ano_combined_score"].to_numpy(float),
    }

    # Đối chứng không nhãn trên P1+P4 để tách "thiếu nhãn" khỏi "khác đặc trưng"
    p14_cols = beh_cols + p4_cols
    det_if_p14 = train_novelty_detector(
        tr[p14_cols], method="isolation_forest", params={"n_estimators": 200, "max_samples": 4096, "random_state": 42, "n_jobs": 1}
    )
    det_lof_p14 = train_novelty_detector(
        tr[p14_cols], method="lof", params={"n_neighbors": 30, "max_samples": 10_000, "random_state": 42, "algorithm": "brute", "n_jobs": 1}
    )
    scores["đối chứng không nhãn: Isolation Forest (P1+P4)"] = score_novelty(det_if_p14, va[p14_cols])
    scores["đối chứng không nhãn: LOF (P1+P4)"] = score_novelty(det_lof_p14, va[p14_cols])

    # 2. Mô hình CÓ GIÁM SÁT (tham số mặc định src/eval/baseline.py)
    lr_p1 = train_baseline(tr[beh_cols], tr["label"], "logistic_regression")
    lr_p4 = train_baseline(tr[p4_cols], tr["label"], "logistic_regression")
    lr_p14 = train_baseline(tr[p14_cols], tr["label"], "logistic_regression")
    scores["LR chỉ P4"] = predict_baseline(lr_p4, va)
    scores["LR đủ P1"] = predict_baseline(lr_p1, va)
    scores["LR P1+P4"] = predict_baseline(lr_p14, va)

    gb_p1 = train_baseline(tr[beh_cols], tr["label"], "lightgbm")
    gb_p4 = train_baseline(tr[p4_cols], tr["label"], "lightgbm")
    gb_p14 = train_baseline(tr[p14_cols], tr["label"], "lightgbm")
    scores["LightGBM P4 chỉ đột biến nhà hàng"] = predict_baseline(train_baseline(tr[prd_cols], tr["label"]), va)
    scores["LightGBM P4 chỉ tốc độ user"] = predict_baseline(train_baseline(tr[usr_cols], tr["label"]), va)
    scores["LightGBM P4 chỉ điểm bất thường"] = predict_baseline(train_baseline(tr[ano_cols], tr["label"]), va)
    scores["LightGBM P1+đột biến nhà hàng"] = predict_baseline(train_baseline(tr[beh_cols + prd_cols], tr["label"]), va)
    scores["LightGBM P1+tốc độ user"] = predict_baseline(train_baseline(tr[beh_cols + usr_cols], tr["label"]), va)
    scores["LightGBM P1+điểm bất thường"] = predict_baseline(train_baseline(tr[beh_cols + ano_cols], tr["label"]), va)
    scores["LightGBM chỉ P4"] = predict_baseline(gb_p4, va)
    scores["LightGBM đủ P1"] = predict_baseline(gb_p1, va)
    scores["LightGBM P1+P4"] = predict_baseline(gb_p14, va)

    kind_map = {k: ("không nhãn" if k.startswith(("không nhãn:", "đối chứng không nhãn:")) else ("LR" if k.startswith("LR ") else "LightGBM")) for k in scores}
    model_df = bootstrap_compare(y, scores, groups=va["user_id"], baseline="LightGBM đủ P1")
    model_df["kind"] = model_df["model"].map(kind_map)
    model_df["filter_rate"] = float(y.mean())
    save_csv(model_df, "models")

    # 3. Điểm vận hành (ngưỡng tối ưu F1 trên Validation và Precision@K)
    op_keys = [
        "không nhãn: đột biến nhà hàng z 30 ngày",
        "không nhãn: Isolation Forest (tmp_*)",
        "không nhãn: LOF (tmp_*)",
        "không nhãn: kết hợp IF+LOF (tmp_*)",
        "đối chứng không nhãn: Isolation Forest (P1+P4)",
        "đối chứng không nhãn: LOF (P1+P4)",
        "LightGBM chỉ P4",
        "LightGBM đủ P1",
        "LightGBM P1+P4",
        "LR P1+P4",
    ]
    op_rows = [{"model": k} | compute_all_metrics(y, scores[k], k_values=[500, 1000, 5000], tune_threshold=True) for k in op_keys]
    save_csv(
        pd.DataFrame(op_rows)[
            [
                "model",
                "best_threshold",
                "f1_at_best_threshold",
                "precision_at_best_threshold",
                "recall_at_best_threshold",
                "precision@500",
                "precision@1000",
                "precision@5000",
            ]
        ],
        "operating_point",
    )

    # 4. Độ quan trọng 24 đặc trưng P4 (mô hình chỉ P4)
    base_p4 = average_precision_score(y, scores["LightGBM chỉ P4"])
    rng, drop = np.random.default_rng(42), {}
    for c in p4_cols:
        aps = [
            average_precision_score(y, predict_baseline(gb_p4, va.assign(**{c: rng.permutation(va[c].to_numpy())})))
            for _ in range(5)
        ]
        drop[c] = base_p4 - float(np.mean(aps))
    imp = pd.DataFrame({"feature": p4_cols, "meaning": [FEATURES[c] for c in p4_cols]})
    imp["ap_drop"] = imp["feature"].map(drop)
    imp["gain"] = imp["feature"].map(feature_importance(gb_p4))
    imp["lr_coef"] = imp["feature"].map(feature_importance(lr_p4))
    save_csv(imp.sort_values("ap_drop", ascending=False), "importance")

    # 5. Phân nhóm theo số review của user (1, 2, 3-9, >=10)
    unsup_candidates = [k for k in scores if k.startswith("không nhãn:")]
    best_unsup = max(unsup_candidates, key=lambda k: model_df.loc[model_df["model"] == k, "ap"].iloc[0])
    seg_series = pd.cut(va["beh_n_reviews"], USER_BINS, labels=USER_LABELS)
    seg_rows = []
    for method_name in (best_unsup, "không nhãn: Isolation Forest (tmp_*)", "LightGBM chỉ P4", "LightGBM đủ P1", "LightGBM P1+P4"):
        if method_name == best_unsup and seg_rows:
            continue
        s_arr = scores[method_name]
        for seg_name in USER_LABELS:
            idx = np.flatnonzero((seg_series == seg_name).to_numpy())
            ci = bootstrap_compare(y[idx], {"m": s_arr[idx]}, groups=va.loc[idx, "user_id"].to_numpy()).iloc[0]
            seg_rows.append(
                {
                    "method": method_name,
                    "user": seg_name,
                    "n_reviews": len(idx),
                    "filter_rate": float(y[idx].mean()),
                    "ap": ci["ap"],
                    "ap_lo": ci["ap_lo"],
                    "ap_hi": ci["ap_hi"],
                    "auc": ci["auc"],
                    "auc_lo": ci["auc_lo"],
                    "auc_hi": ci["auc_hi"],
                }
            )
    # Loại trùng nếu best_unsup chính là Isolation Forest (tmp_*)
    seg_df = pd.DataFrame(seg_rows).drop_duplicates(subset=["method", "user"])
    save_csv(seg_df, "segments")

    (PROJECT_ROOT / "outputs").mkdir(exist_ok=True)
    va[["review_id"]].assign(
        iforest_tmp=scores["không nhãn: Isolation Forest (tmp_*)"],
        lof_tmp=scores["không nhãn: LOF (tmp_*)"],
        combined_tmp=scores["không nhãn: kết hợp IF+LOF (tmp_*)"],
        burst_z_30d=scores["không nhãn: đột biến nhà hàng z 30 ngày"],
        lr_p4=scores["LR chỉ P4"],
        lightgbm_p4=scores["LightGBM chỉ P4"],
        lr_p1_p4=scores["LR P1+P4"],
        lightgbm_p1_p4=scores["LightGBM P1+P4"],
    ).to_parquet(PROJECT_ROOT / "outputs" / "val_scores_anomaly.parquet", index=False)

    return model_df, scores, va


def plot_figures(d: pd.DataFrame, burst_rate_df: pd.DataFrame, burst_user_df: pd.DataFrame, episodes: pd.DataFrame, model_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Hình 1: Chuỗi tuần toàn YelpNYC (Train + Validation) và 2 nhà hàng có đợt đột biến nổi bật
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.4, wspace=0.25)
    ax_top = fig.add_subplot(gs[0, :])
    weekly = (
        d.groupby("snapshot_id", sort=True, as_index=False)
        .agg(n_reviews=("label", "size"), n_filtered=("label", "sum"))
    )
    weekly["dt"] = pd.to_datetime(weekly["snapshot_id"])
    weekly["filter_rate"] = 100.0 * weekly["n_filtered"] / weekly["n_reviews"]
    ax_top.bar(weekly["dt"], weekly["n_reviews"], width=6, color="#6c9ac4", alpha=0.7, label="Số review mỗi tuần")
    ax_top.axvline(pd.Timestamp("2013-12-29"), color="#c0392b", linestyle="--", linewidth=1.4, label="Ranh giới Train / Validation")
    ax_top.set_ylabel("Số review / tuần")
    ax_top.set_title("Lưu lượng review và tỷ lệ bị bộ lọc Yelp ẩn theo tuần (YelpNYC: Train + Validation)", pad=24)
    ax_r = ax_top.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(weekly["dt"], weekly["filter_rate"].rolling(4, min_periods=1).mean(), color="#d35400", linewidth=1.6, label="Tỷ lệ bị lọc (TB trượt 4 tuần)")
    ax_r.set_ylabel("Tỷ lệ bị lọc (%)")
    ax_r.set_ylim(0, max(28, float(weekly["filter_rate"].rolling(4, min_periods=1).mean().max()) + 3))
    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    ax_top.xaxis.set_major_locator(mdates.YearLocator())
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Chọn 2 nhà hàng có đợt đột biến lớn, tách nhau để minh họa rõ
    top_prods = []
    if not episodes.empty:
        for pid in episodes["product_id"]:
            if pid not in top_prods:
                top_prods.append(pid)
            if len(top_prods) == 2:
                break
    for i, pid in enumerate(top_prods):
        ax = fig.add_subplot(gs[1, i])
        sub = d[d["product_id"].astype(str) == str(pid)].copy()
        ep_row = episodes[episodes["product_id"].astype(str) == str(pid)].iloc[0]
        pw = (
            sub.groupby("snapshot_id", sort=True, as_index=False)
            .agg(
                n_total=("label", "size"),
                n_filt=("label", "sum"),
                is_burst=("tmp_prd_is_burst_7d", "max"),
                is_burst30=("tmp_prd_is_burst_30d", "max"),
            )
        )
        pw["dt"] = pd.to_datetime(pw["snapshot_id"])
        pw["n_shown"] = pw["n_total"] - pw["n_filt"]
        pw["base12"] = pw["n_total"].shift(1).rolling(12, min_periods=2).mean()
        center = pd.to_datetime(ep_row["start_week"])
        win = pw[(pw["dt"] >= center - pd.Timedelta(days=180)) & (pw["dt"] <= center + pd.Timedelta(days=180))]
        if win.empty:
            win = pw
        ax.bar(win["dt"], win["n_shown"], width=5.5, color="#8faadc", label="Hiển thị")
        ax.bar(win["dt"], win["n_filt"], bottom=win["n_shown"], width=5.5, color="#c0392b", label="Bị lọc")
        ax.plot(win["dt"], win["base12"], color="#2c3e50", linestyle="--", linewidth=1.3, label="Nền 12 tuần trước")
        for b_dt in win.loc[(win["is_burst"] == 1) | (win["is_burst30"] == 1), "dt"]:
            ax.axvspan(b_dt - pd.Timedelta(days=3.5), b_dt + pd.Timedelta(days=3.5), color="#f39c12", alpha=0.18, zorder=0)
        ax.set_title(f"Nhà hàng {pid} (đợt từ {ep_row['start_week']}: {int(ep_row['n_reviews'])} review, {ep_row['filter_rate']:.0%} bị lọc)")
        ax.set_ylabel("Số review / tuần")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
        ax.tick_params(axis="x", rotation=25)
        if i == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=8.5)

    fig.savefig(FIG_DIR / "anomaly_burst_timeline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Hình 2: Tỷ lệ bị lọc theo z đột biến 30 ngày & kiểm soát theo số review của user
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    z_order = Z_LABELS + ["thiếu lịch sử nền"]
    for sp_name, offset, color, label in (("train", -0.18, "#2980b9", "Train"), ("val", 0.18, "#d35400", "Validation")):
        sub = burst_rate_df[(burst_rate_df["split"] == sp_name) & (burst_rate_df["criterion"] == "z đột biến 30 ngày")].set_index("group")
        xs = np.arange(len(z_order))
        vals = [100.0 * sub.loc[k, "filter_rate"] if k in sub.index else np.nan for k in z_order]
        lo = [100.0 * (sub.loc[k, "filter_rate"] - sub.loc[k, "rate_lo"]) if k in sub.index else 0.0 for k in z_order]
        hi = [100.0 * (sub.loc[k, "rate_hi"] - sub.loc[k, "filter_rate"]) if k in sub.index else 0.0 for k in z_order]
        ax1.bar(xs + offset, vals, width=0.35, color=color, alpha=0.85, label=label, yerr=[lo, hi], capsize=2.5)
    ax1.set_xticks(np.arange(len(z_order)))
    ax1.set_xticklabels(["< -0,5", "-0,5–0,5", "0,5–1,5", "1,5–2,5", "2,5–4,0", "≥ 4,0", "Thiếu nền"], rotation=25, ha="right")
    ax1.set_ylabel("Tỷ lệ bị lọc (%)")
    ax1.set_title("Tỷ lệ bị lọc theo điểm đột biến 30 ngày của nhà hàng")
    ax1.legend(frameon=False)

    ux = np.arange(len(USER_LABELS))
    for flag_lbl, offset, color in (("bình thường", -0.18, "#5d6d7e"), ("trong đợt đột biến", 0.18, "#c0392b")):
        sub = burst_user_df[burst_user_df["burst"] == flag_lbl].set_index("user")
        vals = [100.0 * sub.loc[k, "filter_rate"] for k in USER_LABELS]
        lo = [100.0 * (sub.loc[k, "filter_rate"] - sub.loc[k, "rate_lo"]) for k in USER_LABELS]
        hi = [100.0 * (sub.loc[k, "rate_hi"] - sub.loc[k, "filter_rate"]) for k in USER_LABELS]
        ax2.bar(ux + offset, vals, width=0.35, color=color, alpha=0.88, label=flag_lbl.capitalize(), yerr=[lo, hi], capsize=2.5)
    ax2.set_xticks(ux)
    ax2.set_xticklabels(USER_LABELS)
    ax2.set_ylabel("Tỷ lệ bị lọc (%)")
    ax2.set_title("Trong và ngoài đột biến theo số review của user (Train + Val)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "anomaly_burst_filter_rate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Hình 3: So sánh AP phương pháp không nhãn với P4 có giám sát, P1 hành vi và P1+P4
    show_models = [
        "không nhãn: đột biến nhà hàng z 7 ngày",
        "không nhãn: đột biến nhà hàng z 30 ngày",
        "không nhãn: đột biến tương đối 30 ngày",
        "không nhãn: tỷ trọng nhà hàng 30 ngày",
        "không nhãn: số review user trong tuần",
        "không nhãn: Isolation Forest (tmp_*)",
        "không nhãn: Isolation Forest (tmp_prd_*)",
        "không nhãn: LOF (tmp_*)",
        "không nhãn: kết hợp IF+LOF (tmp_*)",
        "đối chứng không nhãn: Isolation Forest (P1+P4)",
        "đối chứng không nhãn: LOF (P1+P4)",
        "LR chỉ P4",
        "LightGBM chỉ P4",
        "LightGBM đủ P1",
        "LightGBM P1+P4",
    ]
    mdf = model_df.set_index("model").loc[[m for m in show_models if m in set(model_df["model"])]]
    mdf = mdf.iloc[::-1]  # vẽ từ dưới lên để mô hình mạnh nằm trên
    colors = [
        "#2980b9" if m.startswith("không nhãn:") else ("#8e44ad" if m.startswith("đối chứng") else "#c0392b" if "P1+P4" in m else "#2c3e50")
        for m in mdf.index
    ]
    fig, ax = plt.subplots(figsize=(10.8, 6.6))
    ys = np.arange(len(mdf))
    ax.barh(ys, mdf["ap"], color=colors, alpha=0.88, height=0.62)
    xerr = [mdf["ap"] - mdf["ap_lo"], mdf["ap_hi"] - mdf["ap"]]
    ax.errorbar(mdf["ap"], ys, xerr=xerr, fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5)
    base_rate = float(mdf["filter_rate"].iloc[0])
    ax.axvline(base_rate, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Đoán bừa (AP = {base_rate:.3f})")
    ax.set_yticks(ys)
    ax.set_yticklabels(mdf.index, fontsize=9)
    ax.set_xlim(0, float(mdf["ap_hi"].max()) + 0.03)
    ax.set_xlabel("Average Precision (AP) trên Validation (khoảng tin cậy 95% theo user)")
    ax.set_title("Phương pháp không nhãn P4 so với baseline hành vi P1 và mô hình P1+P4", pad=26)
    for y_pos, ap_val, hi_val in zip(ys, mdf["ap"], mdf["ap_hi"]):
        ax.text(hi_val + 0.003, y_pos, f"{ap_val:.3f}", va="center", fontsize=8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=1, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "anomaly_unsupervised_vs_behavior.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = INTERIM / "yelpnyc"
    d = load_labels().merge(pd.read_parquet(root / "feat_behavior.parquet"), on="review_id", validate="1:1")
    d = d.merge(pd.read_parquet(root / "feat_anomaly.parquet"), on="review_id", validate="1:1")
    d = d.merge(load_reviews()[["review_id", "user_id", "product_id", "timestamp", "snapshot_id"]], on="review_id", validate="1:1")
    d["label"] = d["label"].astype(int)

    burst_rate_df, burst_user_df, episodes = analyze_bursts(d)
    model_df, _scores, _va = analyze_models(d)
    plot_figures(d, burst_rate_df, burst_user_df, episodes, model_df)
    print(f"\nĐã lưu biểu đồ vào {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
