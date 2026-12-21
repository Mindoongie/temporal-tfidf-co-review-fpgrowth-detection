"""P4: đặc trưng thời gian và phát hiện đột biến theo nhà hàng (thuần Python, không dùng nhãn).

Quy tắc tính (khớp docs/snapshot.md và docs/data.md):
  * Mọi đặc trưng chỉ đọc review có ngày <= Chủ nhật cuối tuần của review đang xét.
  * Đặc trưng theo ngày (`tmp_prd_cnt_1d`, `tmp_prd_days_since_prev`, `tmp_prd_daily_spike_ratio`)
    chỉ nhìn tới hết ngày của review (nằm trong tuần của review).
  * Không phá hòa theo `review_id` hay thứ tự dòng: mọi thống kê đều gộp theo `(entity, day)` trước.
  * Chưa đủ lịch sử nền thì để NaN, không điền 0 hay trung bình toàn cục.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1900-01-01")
_STRIDE = 1_000_000  # > 2.700 năm, bảo đảm khóa entity*STRIDE + day_i không đụng nhau
_LABEL_COLS = ("label", "label_raw")

# Thứ tự này là thứ tự cột trong bảng đặc trưng.
TEMPORAL_FEATURES: dict[str, str] = {
    "tmp_prd_cnt_1d": "Số review của nhà hàng trong cùng ngày",
    "tmp_prd_cnt_7d": "Số review của nhà hàng trong tuần của review",
    "tmp_prd_cnt_30d": "Số review của nhà hàng trong 30 ngày kết thúc ở hết tuần",
    "tmp_prd_active_days_7d": "Số ngày nhà hàng có review trong tuần",
    "tmp_prd_burst_ratio_7d": "Tỷ lệ đột biến 7 ngày của nhà hàng so với nền tối đa 12 tuần trước",
    "tmp_prd_burst_z_7d": "Điểm z đột biến 7 ngày của nhà hàng so với nền tối đa 12 tuần trước",
    "tmp_prd_is_burst_7d": "Cờ đột biến 7 ngày (cnt>=3, z>=2.5, ratio>=2.0)",
    "tmp_prd_burst_ratio_30d": "Tỷ lệ đột biến 30 ngày của nhà hàng so với nền tối đa 90 ngày trước",
    "tmp_prd_burst_z_30d": "Điểm z đột biến 30 ngày của nhà hàng so với nền tối đa 90 ngày trước",
    "tmp_prd_is_burst_30d": "Cờ đột biến 30 ngày (cnt>=5, z>=2.5, ratio>=1.8)",
    "tmp_prd_rel_burst_30d": "Đột biến 30 ngày của nhà hàng tương đối so với toàn nền tảng Yelp",
    "tmp_prd_share_30d": "Tỷ trọng review của nhà hàng tập trung trong 30 ngày gần nhất",
    "tmp_prd_rating_shift_30d": "Chênh lệch số sao TB 30 ngày gần nhất so với lịch sử trước đó",
    "tmp_prd_extreme_shift_30d": "Chênh lệch tỷ lệ 1/5 sao 30 ngày gần nhất so với lịch sử trước đó",
    "tmp_prd_days_since_prev": "Số ngày từ ngày hoạt động liền trước của nhà hàng",
    "tmp_prd_daily_spike_ratio": "Tỷ lệ tăng đột ngột trong ngày so với TB ngày 30 ngày liền trước",
    "tmp_usr_cnt_7d": "Số review user viết trong tuần của review",
    "tmp_usr_cnt_30d": "Số review user viết trong 30 ngày kết thúc ở hết tuần",
    "tmp_usr_share_30d": "Tỷ trọng review của user tập trung trong 30 ngày gần nhất",
    "tmp_usr_burst_ratio_30d": "Tỷ lệ tăng tốc độ viết 30 ngày của user so với nền 90 ngày trước",
}


def _day_index(timestamps: pd.Series) -> np.ndarray:
    """Mã hóa ngày về số nguyên tính từ EPOCH cố định (không phụ thuộc min date của dữ liệu)."""
    day = pd.to_datetime(timestamps).dt.normalize()
    return (day - EPOCH).dt.days.to_numpy(dtype=np.int64)


def _prefix_table(df: pd.DataFrame, code_col: str, val_cols: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Dựng bảng khóa `code*_STRIDE + day_i` đã sắp xếp kèm mảng prefix sum."""
    codes = df[code_col].to_numpy(dtype=np.int64)
    days = df["day_i"].to_numpy(dtype=np.int64)
    keys = codes * _STRIDE + days
    prefix = {}
    for col in val_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        p = np.empty(len(arr) + 1, dtype=np.float64)
        p[0] = 0.0
        np.cumsum(arr, out=p[1:])
        prefix[col] = p
    first_days = df.groupby(code_col, sort=True)["day_i"].min().to_numpy(dtype=np.int64)
    return keys, prefix, first_days


def _range_sum(
    keys: np.ndarray,
    prefix: np.ndarray,
    codes: np.ndarray,
    lo_excl: np.ndarray,
    hi_incl: np.ndarray,
    first_days: np.ndarray,
) -> np.ndarray:
    """Tổng giá trị của mỗi `code` trong khoảng ngày `(lo_excl, hi_incl]`."""
    safe_floor = first_days[codes] - 1
    lo_safe = np.maximum(lo_excl, safe_floor)
    hi_safe = np.maximum(hi_incl, lo_safe)
    idx_hi = np.searchsorted(keys, codes * _STRIDE + hi_safe, side="right")
    idx_lo = np.searchsorted(keys, codes * _STRIDE + lo_safe, side="right")
    return prefix[idx_hi] - prefix[idx_lo]


def _cum_sum(
    keys: np.ndarray,
    prefix: np.ndarray,
    codes: np.ndarray,
    hi_incl: np.ndarray,
    first_days: np.ndarray,
) -> np.ndarray:
    """Tổng cộng dồn của mỗi `code` từ trước tới hết ngày `hi_incl`."""
    safe_floor = first_days[codes] - 1
    hi_safe = np.maximum(hi_incl, safe_floor)
    idx_hi = np.searchsorted(keys, codes * _STRIDE + hi_safe, side="right")
    idx_lo = np.searchsorted(keys, codes * _STRIDE + safe_floor, side="right")
    return prefix[idx_hi] - prefix[idx_lo]


def _platform_range_sum(
    plat_days: np.ndarray,
    plat_prefix: np.ndarray,
    lo_excl: np.ndarray,
    hi_incl: np.ndarray,
) -> np.ndarray:
    hi_safe = hi_incl
    lo_safe = np.minimum(lo_excl, hi_safe)
    return plat_prefix[np.searchsorted(plat_days, hi_safe, side="right")] - plat_prefix[
        np.searchsorted(plat_days, lo_safe, side="right")
    ]


def temporal_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """Trả về `review_id` + 20 cột `tmp_*` đúng thứ tự dòng của `reviews`."""
    cols = ["review_id"] + list(TEMPORAL_FEATURES)
    if reviews.empty:
        out = pd.DataFrame({c: pd.Series(dtype=np.float32) for c in TEMPORAL_FEATURES})
        out.insert(0, "review_id", pd.Series(dtype="string"))
        return out[cols]

    day = pd.to_datetime(reviews["timestamp"]).dt.normalize().reset_index(drop=True)
    day_i = (day - EPOCH).dt.days.to_numpy(dtype=np.int64)
    week_i = day_i + (6 - day.dt.dayofweek.to_numpy(dtype=np.int64))

    p_code = pd.factorize(reviews["product_id"], sort=False)[0].astype(np.int64)
    u_code = pd.factorize(reviews["user_id"], sort=False)[0].astype(np.int64)
    if "rating" in reviews.columns:
        rating = pd.to_numeric(reviews["rating"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        rating = np.full(len(reviews), np.nan, dtype=np.float64)
    has_rating = ~np.isnan(rating)
    rating_val = np.where(has_rating, rating, 0.0)
    extreme_val = np.where(has_rating & ((rating == 1.0) | (rating == 5.0)), 1.0, 0.0)

    work = pd.DataFrame(
        {
            "p": p_code,
            "u": u_code,
            "day_i": day_i,
            "rated": has_rating.astype(np.float64),
            "r_sum": rating_val,
            "ext": extreme_val,
        }
    )

    # 1. Bảng theo (nhà hàng, ngày)
    pd_agg = (
        work.groupby(["p", "day_i"], sort=True, as_index=False)
        .agg(cnt=("p", "size"), rated=("rated", "sum"), r_sum=("r_sum", "sum"), ext=("ext", "sum"))
    )
    pd_agg["cnt"] = pd_agg["cnt"].astype(np.float64)
    pd_agg["active"] = 1.0
    pd_agg["prev_day"] = pd_agg.groupby("p", sort=True)["day_i"].shift(1)
    pd_agg["days_since_prev"] = (pd_agg["day_i"] - pd_agg["prev_day"]).astype(np.float64)

    p_keys, p_pref, p_first = _prefix_table(pd_agg, "p", ["cnt", "active", "rated", "r_sum", "ext"])
    # Ánh xạ đặc trưng cấp (p, day_i) về từng review
    row_p_keys = p_code * _STRIDE + day_i
    pd_pos = np.searchsorted(p_keys, row_p_keys)
    cnt_1d = pd_agg["cnt"].to_numpy(dtype=np.float64)[pd_pos]
    days_since_prev = pd_agg["days_since_prev"].to_numpy(dtype=np.float64)[pd_pos]

    # 2. Bảng theo (user, ngày)
    ud_agg = work.groupby(["u", "day_i"], sort=True, as_index=False).agg(cnt=("u", "size"))
    ud_agg["cnt"] = ud_agg["cnt"].astype(np.float64)
    u_keys, u_pref, u_first = _prefix_table(ud_agg, "u", ["cnt"])

    # 3. Bảng toàn nền tảng theo ngày (để chuẩn hóa đột biến khỏi tăng trưởng chung)
    plat = work.groupby("day_i", sort=True, as_index=False).agg(cnt=("p", "size"))
    plat_days = plat["day_i"].to_numpy(dtype=np.int64)
    plat_pref = np.empty(len(plat) + 1, dtype=np.float64)
    plat_pref[0] = 0.0
    np.cumsum(plat["cnt"].to_numpy(dtype=np.float64), out=plat_pref[1:])

    # 4. Đặc trưng cửa sổ 7 ngày & 30 ngày của nhà hàng (neo ở Chủ nhật week_i)
    w7_lo = week_i - 7
    w30_lo = week_i - 30
    prd_cnt_7d = _range_sum(p_keys, p_pref["cnt"], p_code, w7_lo, week_i, p_first)
    prd_cnt_30d = _range_sum(p_keys, p_pref["cnt"], p_code, w30_lo, week_i, p_first)
    prd_active_days_7d = _range_sum(p_keys, p_pref["active"], p_code, w7_lo, week_i, p_first)
    prd_cum_week = _cum_sum(p_keys, p_pref["cnt"], p_code, week_i, p_first)
    prd_share_30d = prd_cnt_30d / np.maximum(prd_cum_week, 1.0)

    # Nền 7 ngày: tối đa 12 tuần liền trước (w7_lo - 7*m_w, w7_lo]
    first_p_row = p_first[p_code]
    prior_days_7 = w7_lo - first_p_row
    m_w = np.clip(prior_days_7 // 7, 0, 12)
    valid_7 = prior_days_7 >= 14

    sum_w = np.zeros(len(reviews), dtype=np.float64)
    sum2_w = np.zeros(len(reviews), dtype=np.float64)
    for b in range(1, 13):
        hi_b = w7_lo - 7 * (b - 1)
        lo_b = w7_lo - 7 * b
        c_b = _range_sum(p_keys, p_pref["cnt"], p_code, lo_b, hi_b, p_first)
        mask_b = m_w >= b
        sum_w += np.where(mask_b, c_b, 0.0)
        sum2_w += np.where(mask_b, c_b * c_b, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_7 = np.where(valid_7, sum_w / np.maximum(m_w, 1), np.nan)
        var_7 = np.where(valid_7, np.maximum(sum2_w / np.maximum(m_w, 1) - mu_7 * mu_7, 0.0), np.nan)
        burst_ratio_7d = np.where(valid_7, (prd_cnt_7d + 1.0) / (mu_7 + 1.0), np.nan)
        burst_z_7d = np.where(valid_7, (prd_cnt_7d - mu_7) / np.sqrt(np.maximum(mu_7, var_7) + 1.0), np.nan)
    is_burst_7d = (valid_7 & (prd_cnt_7d >= 3.0) & (burst_z_7d >= 2.5) & (burst_ratio_7d >= 2.0)).astype(np.float64)

    # Nền 30 ngày: tối đa 90 ngày liền trước (w30_lo - b_days, w30_lo]
    prior_days_30 = w30_lo - first_p_row
    b_days = np.clip(prior_days_30, 0, 90)
    valid_30 = prior_days_30 >= 30
    base_lo_30 = w30_lo - b_days
    cnt_base90 = _range_sum(p_keys, p_pref["cnt"], p_code, base_lo_30, w30_lo, p_first)

    # Phương sai theo tối đa 3 khối 30 ngày gần nhất khi có ít nhất 2 khối
    m_b = np.clip(prior_days_30 // 30, 0, 3)
    sum_b = np.zeros(len(reviews), dtype=np.float64)
    sum2_b = np.zeros(len(reviews), dtype=np.float64)
    for b in range(1, 4):
        hi_b = w30_lo - 30 * (b - 1)
        lo_b = w30_lo - 30 * b
        c_b = _range_sum(p_keys, p_pref["cnt"], p_code, lo_b, hi_b, p_first)
        mask_b = m_b >= b
        sum_b += np.where(mask_b, c_b, 0.0)
        sum2_b += np.where(mask_b, c_b * c_b, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_30 = np.where(valid_30, cnt_base90 * 30.0 / np.maximum(b_days, 1), np.nan)
        mean_b = np.where(m_b >= 2, sum_b / np.maximum(m_b, 1), 0.0)
        var_30 = np.where(m_b >= 2, np.maximum(sum2_b / np.maximum(m_b, 1) - mean_b * mean_b, 0.0), 0.0)
        burst_ratio_30d = np.where(valid_30, (prd_cnt_30d + 1.0) / (mu_30 + 1.0), np.nan)
        burst_z_30d = np.where(valid_30, (prd_cnt_30d - mu_30) / np.sqrt(np.maximum(mu_30, var_30) + 1.0), np.nan)
    is_burst_30d = (
        valid_30 & (prd_cnt_30d >= 5.0) & (burst_z_30d >= 2.5) & (burst_ratio_30d >= 1.8)
    ).astype(np.float64)

    # Đột biến 30 ngày tương đối so với toàn nền tảng Yelp
    plat_30 = _platform_range_sum(plat_days, plat_pref, w30_lo, week_i)
    plat_base90 = _platform_range_sum(plat_days, plat_pref, base_lo_30, w30_lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_recent = (prd_cnt_30d + 0.5) / (plat_30 + 10.0)
        rate_base = (cnt_base90 + 0.5) / (plat_base90 + 10.0)
        rel_burst_30d = np.where(valid_30, rate_recent / rate_base, np.nan)

    # 5. Dịch chuyển số sao & tỷ lệ sao cực đoan (30 ngày gần nhất so với lịch sử trước đó)
    n_rated_30d = _range_sum(p_keys, p_pref["rated"], p_code, w30_lo, week_i, p_first)
    sum_r_30d = _range_sum(p_keys, p_pref["r_sum"], p_code, w30_lo, week_i, p_first)
    sum_ext_30d = _range_sum(p_keys, p_pref["ext"], p_code, w30_lo, week_i, p_first)
    n_rated_before = _cum_sum(p_keys, p_pref["rated"], p_code, w30_lo, p_first)
    sum_r_before = _cum_sum(p_keys, p_pref["r_sum"], p_code, w30_lo, p_first)
    sum_ext_before = _cum_sum(p_keys, p_pref["ext"], p_code, w30_lo, p_first)
    valid_shift = (n_rated_before >= 3.0) & (n_rated_30d > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rating_shift_30d = np.where(valid_shift, sum_r_30d / n_rated_30d - sum_r_before / n_rated_before, np.nan)
        extreme_shift_30d = np.where(valid_shift, sum_ext_30d / n_rated_30d - sum_ext_before / n_rated_before, np.nan)

    # 6. Tỷ lệ đột biến trong ngày so với TB ngày trong 30 ngày liền trước (không gồm chính ngày đó)
    prior_days_1 = day_i - first_p_row
    valid_1 = prior_days_1 >= 7
    b1 = np.clip(prior_days_1, 0, 30)
    cnt_prior30_day = _range_sum(p_keys, p_pref["cnt"], p_code, day_i - 1 - b1, day_i - 1, p_first)
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_spike_ratio = np.where(valid_1, cnt_1d / ((cnt_prior30_day / np.maximum(b1, 1)) + 0.1), np.nan)

    # 7. Tốc độ thời gian của user (neo ở Chủ nhật week_i)
    usr_cnt_7d = _range_sum(u_keys, u_pref["cnt"], u_code, w7_lo, week_i, u_first)
    usr_cnt_30d = _range_sum(u_keys, u_pref["cnt"], u_code, w30_lo, week_i, u_first)
    usr_cum_week = _cum_sum(u_keys, u_pref["cnt"], u_code, week_i, u_first)
    usr_share_30d = usr_cnt_30d / np.maximum(usr_cum_week, 1.0)

    u_prior_days_30 = w30_lo - u_first[u_code]
    u_valid_30 = u_prior_days_30 >= 30
    u_b = np.clip(u_prior_days_30, 0, 90)
    u_cnt_base90 = _range_sum(u_keys, u_pref["cnt"], u_code, w30_lo - u_b, w30_lo, u_first)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_mu_30 = np.where(u_valid_30, u_cnt_base90 * 30.0 / np.maximum(u_b, 1), np.nan)
        usr_burst_ratio_30d = np.where(u_valid_30, (usr_cnt_30d + 1.0) / (u_mu_30 + 1.0), np.nan)

    out = pd.DataFrame(
        {
            "tmp_prd_cnt_1d": cnt_1d,
            "tmp_prd_cnt_7d": prd_cnt_7d,
            "tmp_prd_cnt_30d": prd_cnt_30d,
            "tmp_prd_active_days_7d": prd_active_days_7d,
            "tmp_prd_burst_ratio_7d": burst_ratio_7d,
            "tmp_prd_burst_z_7d": burst_z_7d,
            "tmp_prd_is_burst_7d": is_burst_7d,
            "tmp_prd_burst_ratio_30d": burst_ratio_30d,
            "tmp_prd_burst_z_30d": burst_z_30d,
            "tmp_prd_is_burst_30d": is_burst_30d,
            "tmp_prd_rel_burst_30d": rel_burst_30d,
            "tmp_prd_share_30d": prd_share_30d,
            "tmp_prd_rating_shift_30d": rating_shift_30d,
            "tmp_prd_extreme_shift_30d": extreme_shift_30d,
            "tmp_prd_days_since_prev": days_since_prev,
            "tmp_prd_daily_spike_ratio": daily_spike_ratio,
            "tmp_usr_cnt_7d": usr_cnt_7d,
            "tmp_usr_cnt_30d": usr_cnt_30d,
            "tmp_usr_share_30d": usr_share_30d,
            "tmp_usr_burst_ratio_30d": usr_burst_ratio_30d,
        }
    )[list(TEMPORAL_FEATURES)].astype(np.float32)
    out.insert(0, "review_id", reviews["review_id"].to_numpy())
    return out


def temporal_eda(reviews: pd.DataFrame, cutoff=None) -> dict[str, pd.DataFrame]:
    """Phân tích mô tả chuỗi thời gian (thay thế `temporal.mjs`), bỏ nhãn và không nhìn sau `cutoff`.

    Trả về dict gồm 4 DataFrame:
      * `daily`: đủ từng ngày từ ngày đầu tiên đến `cutoff` (ngày thiếu điền 0).
      * `weekly`: tổng số review theo tuần (`week_start` thứ Hai, `snapshot_id` Chủ nhật).
      * `product_weekly`: số review theo `(product_id, snapshot_id)` kèm chỉ số đột biến 7 ngày.
      * `product_daily_spikes`: ứng viên đột biến theo ngày (đủ 7 ngày nền liền trước,
        `review_count >= 3` và `review_count > prior_7d_daily_mean + 3 * prior_7d_daily_std`).
    """
    df = reviews.drop(columns=[c for c in _LABEL_COLS if c in reviews.columns]).copy()
    df["day"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    if cutoff is not None:
        cutoff_ts = pd.Timestamp(cutoff).normalize()
        df = df.loc[df["day"] <= cutoff_ts]
    else:
        cutoff_ts = df["day"].max() if not df.empty else None
    if df.empty or cutoff_ts is None or pd.isna(cutoff_ts):
        raise ValueError("Không có review nào tại hoặc trước mốc cắt (cutoff).")

    # 1. Chuỗi theo ngày (điền 0 cho ngày thiếu)
    first_day = df["day"].min()
    all_days = pd.date_range(first_day, cutoff_ts, freq="D")
    daily_cnt = df.groupby("day").size().reindex(all_days, fill_value=0)
    daily = pd.DataFrame({"date": all_days.strftime("%Y-%m-%d"), "review_count": daily_cnt.to_numpy(dtype=np.int64)})

    # 2. Chuỗi theo tuần (thứ Hai -> Chủ nhật)
    week_start = all_days - pd.to_timedelta(all_days.dayofweek, unit="D")
    snapshot_end = week_start + pd.Timedelta(days=6)
    weekly = (
        pd.DataFrame(
            {
                "week_start": week_start.strftime("%Y-%m-%d"),
                "snapshot_id": snapshot_end.strftime("%Y-%m-%d"),
                "review_count": daily_cnt.to_numpy(dtype=np.int64),
            }
        )
        .groupby(["week_start", "snapshot_id"], sort=True, as_index=False)["review_count"]
        .sum()
    )

    # 3. Chuỗi tuần theo nhà hàng kèm chỉ số đột biến 7 ngày (lấy từ `temporal_features`)
    tf = temporal_features(df)
    df_week = df["day"] + pd.to_timedelta(6 - df["day"].dt.dayofweek, unit="D")
    pw = (
        pd.DataFrame(
            {
                "product_id": df["product_id"].to_numpy(),
                "snapshot_id": df_week.dt.strftime("%Y-%m-%d").to_numpy(),
                "review_count": 1,
                "burst_ratio_7d": tf["tmp_prd_burst_ratio_7d"].to_numpy(dtype=np.float64),
                "burst_z_7d": tf["tmp_prd_burst_z_7d"].to_numpy(dtype=np.float64),
                "is_burst_7d": tf["tmp_prd_is_burst_7d"].to_numpy(dtype=np.float64),
            }
        )
        .groupby(["product_id", "snapshot_id"], sort=True, as_index=False)
        .agg(
            review_count=("review_count", "sum"),
            burst_ratio_7d=("burst_ratio_7d", "first"),
            burst_z_7d=("burst_z_7d", "first"),
            is_burst_7d=("is_burst_7d", "max"),
        )
    )

    # 4. Ứng viên đột biến theo ngày (chỉ tính cho ngày có review >= 3 và đủ 7 ngày nền liền trước)
    day_i = (df["day"] - EPOCH).dt.days.to_numpy(dtype=np.int64)
    p_codes, p_uniques = pd.factorize(df["product_id"], sort=True)
    p_codes = p_codes.astype(np.int64)
    pd_cnt = (
        pd.DataFrame({"p": p_codes, "day_i": day_i})
        .groupby(["p", "day_i"], sort=True, as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
    )
    pd_cnt["review_count"] = pd_cnt["review_count"].astype(np.float64)
    p_keys, p_pref, p_first = _prefix_table(pd_cnt, "p", ["review_count"])

    cand = pd_cnt.loc[pd_cnt["review_count"] >= 3.0].copy()
    if not cand.empty:
        cp = cand["p"].to_numpy(dtype=np.int64)
        cd = cand["day_i"].to_numpy(dtype=np.int64)
        enough_hist = (cd - p_first[cp]) >= 7
        cand = cand.loc[enough_hist].copy()
    if cand.empty:
        spikes = pd.DataFrame(
            columns=["product_id", "date", "review_count", "baseline_days", "prior_7d_daily_mean", "prior_7d_daily_std"]
        )
    else:
        cp = cand["p"].to_numpy(dtype=np.int64)
        cd = cand["day_i"].to_numpy(dtype=np.int64)
        # Lấy chính xác số review của 7 ngày liền trước (ngày không có review tính là 0)
        hist = np.column_stack(
            [_range_sum(p_keys, p_pref["review_count"], cp, cd - k - 1, cd - k, p_first) for k in range(1, 8)]
        )
        avg = hist.mean(axis=1)
        std = hist.std(axis=1, ddof=0)
        cnt = cand["review_count"].to_numpy(dtype=np.float64)
        keep = cnt > avg + 3.0 * std
        spikes = pd.DataFrame(
            {
                "product_id": np.asarray(p_uniques, dtype=object)[cp[keep]],
                "date": (EPOCH + pd.to_timedelta(cd[keep], unit="D")).strftime("%Y-%m-%d"),
                "review_count": cnt[keep].astype(np.int64),
                "baseline_days": np.full(int(keep.sum()), 7, dtype=np.int64),
                "prior_7d_daily_mean": avg[keep],
                "prior_7d_daily_std": std[keep],
            }
        ).reset_index(drop=True)

    return {
        "daily": daily,
        "weekly": weekly,
        "product_weekly": pw,
        "product_daily_spikes": spikes,
    }
