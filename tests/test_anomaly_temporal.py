"""P4: đặc trưng thời gian, phát hiện đột biến, điểm bất thường và kiểm rò rỉ."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.anomaly import AnomalyFeatureExtractor, FEATURES, TEMPORAL_FEATURES, temporal_eda, temporal_features
from src.data.leakcheck import (
    check_feature_table,
    check_future_invariance,
    check_label_invariance,
    check_order_invariance,
)
from src.data.mock import make_mock
from src.eval.baseline import feature_importance, predict_baseline, train_baseline


@pytest.fixture(scope="module")
def dense_reviews() -> pd.DataFrame:
    """Dữ liệu mock dồn lịch để có nhiều review cùng nhà hàng, cùng user và cùng ngày."""
    r = make_mock(n_users=70, n_products=10, n_reviews=500, n_groups=3, seed=9)["reviews"]
    t0 = r["timestamp"].min()
    r["timestamp"] = t0 + pd.to_timedelta((r["timestamp"] - t0).dt.days // 6, unit="D")
    return r.reset_index(drop=True)


def _brute_force(reviews: pd.DataFrame) -> pd.DataFrame:
    """Định nghĩa chậm nhưng hiển nhiên để đối chiếu từng cột với bản vector hóa."""
    r = reviews.copy()
    r["day"] = pd.to_datetime(r["timestamp"]).dt.normalize()
    r["rating"] = r["rating"].astype(float)
    rows = []
    for x in r.itertuples():
        w = x.day + pd.Timedelta(days=6 - x.day.dayofweek)
        seen = r[r["day"] <= w]
        p = seen[seen["product_id"] == x.product_id]
        u = seen[seen["user_id"] == x.user_id]
        p_first = p["day"].min()
        u_first = u["day"].min()

        p_7 = p[(p["day"] > w - pd.Timedelta(days=7)) & (p["day"] <= w)]
        p_30 = p[(p["day"] > w - pd.Timedelta(days=30)) & (p["day"] <= w)]
        cnt_1d = int((p["day"] == x.day).sum())
        prev_days = p.loc[p["day"] < x.day, "day"]
        days_since_prev = float((x.day - prev_days.max()).days) if len(prev_days) else np.nan

        prior_days_7 = (w - pd.Timedelta(days=7) - p_first).days
        if prior_days_7 >= 14:
            m_w = min(12, prior_days_7 // 7)
            wc = [
                len(p[(p["day"] > w - pd.Timedelta(days=7 + 7 * b)) & (p["day"] <= w - pd.Timedelta(days=7 * b))])
                for b in range(1, m_w + 1)
            ]
            mu_7 = float(np.mean(wc))
            var_7 = float(np.var(wc, ddof=0))
            ratio_7 = (len(p_7) + 1.0) / (mu_7 + 1.0)
            z_7 = (len(p_7) - mu_7) / np.sqrt(max(mu_7, var_7) + 1.0)
            is_b7 = float(len(p_7) >= 3 and z_7 >= 2.5 and ratio_7 >= 2.0)
        else:
            ratio_7 = z_7 = np.nan
            is_b7 = 0.0

        prior_days_30 = (w - pd.Timedelta(days=30) - p_first).days
        if prior_days_30 >= 30:
            b_days = min(90, prior_days_30)
            base_lo = w - pd.Timedelta(days=30 + b_days)
            base_hi = w - pd.Timedelta(days=30)
            cnt_base = len(p[(p["day"] > base_lo) & (p["day"] <= base_hi)])
            mu_30 = cnt_base * 30.0 / b_days
            m_b = min(3, prior_days_30 // 30)
            if m_b >= 2:
                bc = [
                    len(p[(p["day"] > base_hi - pd.Timedelta(days=30 * b)) & (p["day"] <= base_hi - pd.Timedelta(days=30 * (b - 1)))])
                    for b in range(1, m_b + 1)
                ]
                var_30 = float(np.var(bc, ddof=0))
            else:
                var_30 = 0.0
            ratio_30 = (len(p_30) + 1.0) / (mu_30 + 1.0)
            z_30 = (len(p_30) - mu_30) / np.sqrt(max(mu_30, var_30) + 1.0)
            is_b30 = float(len(p_30) >= 5 and z_30 >= 2.5 and ratio_30 >= 1.8)
            plat_30 = len(seen[(seen["day"] > w - pd.Timedelta(days=30)) & (seen["day"] <= w)])
            plat_base = len(seen[(seen["day"] > base_lo) & (seen["day"] <= base_hi)])
            rel_b30 = ((len(p_30) + 0.5) / (plat_30 + 10.0)) / ((cnt_base + 0.5) / (plat_base + 10.0))
        else:
            ratio_30 = z_30 = rel_b30 = np.nan
            is_b30 = 0.0

        p_before = p[p["day"] <= w - pd.Timedelta(days=30)]["rating"].dropna()
        p_rec_r = p_30["rating"].dropna()
        if len(p_before) >= 3 and len(p_rec_r) > 0:
            r_shift = float(p_rec_r.mean() - p_before.mean())
            e_shift = float(p_rec_r.isin([1.0, 5.0]).mean() - p_before.isin([1.0, 5.0]).mean())
        else:
            r_shift = e_shift = np.nan

        prior_d1 = (x.day - p_first).days
        if prior_d1 >= 7:
            b1 = min(30, prior_d1)
            c_prev = len(p[(p["day"] >= x.day - pd.Timedelta(days=b1)) & (p["day"] < x.day)])
            d_spike = cnt_1d / ((c_prev / b1) + 0.1)
        else:
            d_spike = np.nan

        u_7 = u[(u["day"] > w - pd.Timedelta(days=7)) & (u["day"] <= w)]
        u_30 = u[(u["day"] > w - pd.Timedelta(days=30)) & (u["day"] <= w)]
        u_prior_30 = (w - pd.Timedelta(days=30) - u_first).days
        if u_prior_30 >= 30:
            u_b = min(90, u_prior_30)
            u_base = len(u[(u["day"] > w - pd.Timedelta(days=30 + u_b)) & (u["day"] <= w - pd.Timedelta(days=30))])
            u_mu = u_base * 30.0 / u_b
            u_br30 = (len(u_30) + 1.0) / (u_mu + 1.0)
        else:
            u_br30 = np.nan

        rows.append(
            {
                "review_id": x.review_id,
                "tmp_prd_cnt_1d": float(cnt_1d),
                "tmp_prd_cnt_7d": float(len(p_7)),
                "tmp_prd_cnt_30d": float(len(p_30)),
                "tmp_prd_active_days_7d": float(p_7["day"].nunique()),
                "tmp_prd_burst_ratio_7d": ratio_7,
                "tmp_prd_burst_z_7d": z_7,
                "tmp_prd_is_burst_7d": is_b7,
                "tmp_prd_burst_ratio_30d": ratio_30,
                "tmp_prd_burst_z_30d": z_30,
                "tmp_prd_is_burst_30d": is_b30,
                "tmp_prd_rel_burst_30d": rel_b30,
                "tmp_prd_share_30d": len(p_30) / len(p),
                "tmp_prd_rating_shift_30d": r_shift,
                "tmp_prd_extreme_shift_30d": e_shift,
                "tmp_prd_days_since_prev": days_since_prev,
                "tmp_prd_daily_spike_ratio": d_spike,
                "tmp_usr_cnt_7d": float(len(u_7)),
                "tmp_usr_cnt_30d": float(len(u_30)),
                "tmp_usr_share_30d": len(u_30) / len(u),
                "tmp_usr_burst_ratio_30d": u_br30,
            }
        )
    return pd.DataFrame(rows)


def test_temporal_matches_brute_force(dense_reviews):
    got = temporal_features(dense_reviews)
    want = _brute_force(dense_reviews)
    assert list(got.columns) == ["review_id"] + list(TEMPORAL_FEATURES)
    assert got["tmp_prd_is_burst_7d"].notna().all()
    assert got["tmp_prd_burst_z_7d"].notna().any()
    assert got["tmp_prd_burst_z_30d"].notna().any()
    assert got["tmp_usr_burst_ratio_30d"].notna().any()
    for c in TEMPORAL_FEATURES:
        np.testing.assert_allclose(got[c].to_numpy(float), want[c].to_numpy(float), atol=1e-4, equal_nan=True, err_msg=c)


def test_temporal_no_leak(dense_reviews):
    sundays = pd.date_range(dense_reviews["timestamp"].min(), dense_reviews["timestamp"].max(), freq="W-SUN")
    cutoffs = [sundays[len(sundays) // 2], sundays[-5]]
    full = temporal_features(dense_reviews)
    check_feature_table(full, dense_reviews, "temporal", require_all=True)
    check_future_invariance(temporal_features, dense_reviews, cutoffs, full=full)
    check_label_invariance(temporal_features, dense_reviews, full=full)
    check_order_invariance(temporal_features, dense_reviews, full=full)


def test_full_anomaly_extractor_no_leak_and_bounds(dense_reviews):
    cut = dense_reviews["timestamp"].quantile(0.7)
    train = dense_reviews[dense_reviews["timestamp"] <= cut].assign(split="train")
    ext = AnomalyFeatureExtractor(n_estimators=60, iforest_max_samples=128, lof_max_samples=150, lof_neighbors=15).fit(train)
    full = ext.transform(dense_reviews)
    assert list(full.columns) == ["review_id"] + list(FEATURES)
    assert all(c == "review_id" or c.startswith(("tmp_", "ano_")) for c in full.columns)
    num = full.drop(columns="review_id").to_numpy(dtype=float)
    assert not np.isinf(num).any()
    for c in ("ano_iforest_score", "ano_iforest_burst", "ano_lof_score", "ano_combined_score"):
        vals = full[c].to_numpy(dtype=float)
        assert np.isfinite(vals).all() and (vals >= 0.0).all() and (vals <= 1.0).all()

    sundays = pd.date_range(dense_reviews["timestamp"].min(), dense_reviews["timestamp"].max(), freq="W-SUN")
    cutoffs = [sundays[len(sundays) // 2], sundays[-5]]
    check_feature_table(full, dense_reviews, "anomaly", require_all=True)
    check_future_invariance(ext.transform, dense_reviews, cutoffs, full=full)
    check_label_invariance(ext.transform, dense_reviews, full=full)
    check_order_invariance(ext.transform, dense_reviews, full=full)


def test_fit_rejects_non_train_split(dense_reviews):
    with pytest.raises(ValueError, match="Train"):
        AnomalyFeatureExtractor().fit(dense_reviews.assign(split="val"))


def test_planted_spike_and_temporal_eda():
    rows = [{"review_id": "base", "user_id": "u0", "product_id": "p1", "timestamp": "2024-01-01", "rating": 4}]
    for i in range(6):
        rows.append(
            {
                "review_id": f"s{i}",
                "user_id": f"u{i + 1}",
                "product_id": "p1",
                "timestamp": "2024-01-22",
                "rating": 5,
            }
        )
    # Review tương lai kèm nhãn để kiểm chứng không rò rỉ
    rows.append(
        {"review_id": "fut", "user_id": "u9", "product_id": "p1", "timestamp": "2024-02-20", "rating": 1, "label": 1}
    )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    eda_early = temporal_eda(df, cutoff="2024-01-28")
    assert len(eda_early["daily"]) == 28
    assert int(eda_early["daily"].loc[eda_early["daily"]["date"] == "2024-01-02", "review_count"].iloc[0]) == 0
    assert eda_early["weekly"]["week_start"].iloc[0] == "2024-01-01"
    assert int(eda_early["weekly"]["review_count"].sum()) == 7
    spikes = eda_early["product_daily_spikes"]
    assert len(spikes) == 1 and spikes["date"].iloc[0] == "2024-01-22" and int(spikes["review_count"].iloc[0]) == 6

    # Cắt tương lai không đổi EDA và không dùng nhãn
    eda_base = temporal_eda(df[df["review_id"] != "fut"].drop(columns="label"), cutoff="2024-01-28")
    for key in eda_base:
        pd.testing.assert_frame_equal(eda_early[key], eda_base[key])

    # Đặc trưng đột biến 7 ngày trên chính tuần xảy ra spike (2024-01-22 -> tuần CN 2024-01-28)
    tf = temporal_features(df[df["review_id"] != "fut"]).set_index("review_id")
    assert tf.loc["s0", "tmp_prd_is_burst_7d"] == 1.0
    assert tf.loc["s0", "tmp_prd_burst_z_7d"] > 2.5
    assert tf.loc["base", "tmp_prd_is_burst_7d"] == 0.0
    assert np.isnan(tf.loc["base", "tmp_prd_burst_z_7d"])


def test_single_row_and_models_accept_missing_values(dense_reviews):
    one = pd.DataFrame(
        {"review_id": ["a"], "user_id": ["u"], "product_id": ["p"], "rating": [5], "timestamp": [pd.Timestamp("2014-01-01")]}
    )
    f1 = temporal_features(one).iloc[0]
    assert f1["tmp_prd_cnt_1d"] == 1.0 and f1["tmp_prd_is_burst_7d"] == 0.0 and f1["tmp_prd_is_burst_30d"] == 0.0
    assert np.isnan(f1["tmp_prd_burst_z_7d"]) and np.isnan(f1["tmp_prd_days_since_prev"])

    f = temporal_features(dense_reviews)
    X, y = f.drop(columns="review_id"), dense_reviews["label"].to_numpy(dtype=int)
    assert X.isna().any().any()
    for kind in ("lightgbm", "logistic_regression"):
        m = train_baseline(X, y, kind, {"n_estimators": 30} if kind == "lightgbm" else None)
        p = predict_baseline(m, X)
        assert np.isfinite(p).all()
        assert "tmp_prd_cnt_30d" in feature_importance(m).index
