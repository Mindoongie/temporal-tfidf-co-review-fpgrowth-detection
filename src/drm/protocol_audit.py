"""Rà soát giao thức snapshot trên từng lát dữ liệu (TV1 · GĐ3).

Mỗi hàm `audit_*` trả về dict có khóa `ok` (bool) cùng số liệu để đưa vào báo cáo; không raise để một lần chạy
liệt kê được mọi vấn đề.

  1. `audit_date_only`         timestamp chỉ có ngày (điều kiện để các module thống nhất mốc T_k).
  2. `audit_snapshot_table`    snapshots.parquet đã lưu khớp với tính lại; mốc là Chủ nhật, tăng dần, mỗi review
                               thuộc đúng một lô.
  3. `audit_decision_points`   mốc quyết định T_k của từng review theo cách tính của TV1 (make_cutoffs), TV3
                               (lsh_similarity), TV5 (assign_snapshot_cutoff) và TV4 (công thức của
                               group-temporal.mjs, viết lại bằng Python) phải trùng nhau.
  4. `audit_split`             chia Train/Val/Test của TV5 trên lát: ranh giới nằm giữa hai lô khác nhau, đúng
                               `verify_no_leakage`.
  5. `audit_group_versions`    mọi `mined_through` của phiên bản nhóm là một mốc snapshot.
  6. `invariance_cutoffs`      chọn NHIỀU mốc trải đều dòng thời gian để chạy lại kiểm bất biến tương lai của
                               pipeline (`drm.pipeline.run_leakchecks`); mặc định pipeline chỉ kiểm 2 mốc split.
  7. `time_of_day_demo`        minh họa: nếu dữ liệu có giờ trong ngày thì các module lệch nhau thế nào.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pipeline as _pipeline  # noqa: F401  (thêm gốc repo vào sys.path để import code TV5 `src.*`)
from .snapshot import build_snapshots, make_cutoffs


def _naive(ts) -> pd.Series:
    ts = pd.to_datetime(pd.Series(ts))
    return ts.dt.tz_localize(None) if ts.dt.tz is not None else ts


# --------------------------------------------------------------------------- mốc quyết định của từng module
def decision_tv1(ts: pd.Series, freq: str = "W") -> pd.Series:
    """TV1 (drm.snapshot, groups, group_features cũ): mốc đầu tiên >= timestamp trong make_cutoffs (00:00)."""
    ts = _naive(ts)
    c = make_cutoffs(ts, freq)
    return pd.Series(c.values[np.searchsorted(c.values, ts.values, side="left")], index=ts.index)


def decision_tv3(ts: pd.Series, freq: str = "W") -> pd.Series:
    """TV3 (text_pipeline.lsh_similarity.compute_official_gcs_features)."""
    return _naive(ts).dt.to_period(freq).dt.end_time.dt.normalize()


def decision_tv5(ts: pd.Series, freq: str = "W") -> pd.Series:
    """TV5 (src.temporal_split.assign_snapshot_cutoff) — cuối ngày cuối kỳ (23:59:59)."""
    from src.temporal_split import assign_snapshot_cutoff
    return assign_snapshot_cutoff(_naive(ts), freq=freq)


def decision_tv4(ts: pd.Series) -> pd.Series:
    """TV4 (src/group-temporal.mjs, stage2Weekly): day + ((7 - getUTCDay) % 7) ngày + 1 ngày - 1 ms."""
    ts = _naive(ts)
    day = ts.dt.normalize()
    sun0 = (ts.dt.dayofweek + 1) % 7                      # JS getUTCDay: Chủ nhật = 0
    return day + pd.to_timedelta((7 - sun0) % 7, unit="D") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)


# --------------------------------------------------------------------------- các phép kiểm
def audit_date_only(reviews: pd.DataFrame) -> dict:
    ts = _naive(reviews["timestamp"])
    n = int((ts != ts.dt.normalize()).sum())
    return {"ok": n == 0, "n_with_time_of_day": n}


def audit_snapshot_table(reviews: pd.DataFrame, stored: pd.DataFrame | None, freq: str = "W") -> dict:
    fresh = build_snapshots(reviews, freq)
    issues = []
    cut = pd.to_datetime(fresh["cutoff"])
    if freq == "W" and not (cut.dt.dayofweek == 6).all():
        issues.append("có mốc không phải Chủ nhật")
    if not cut.is_monotonic_increasing or cut.duplicated().any():
        issues.append("mốc không tăng ngặt")
    if int(fresh["n_batch"].sum()) != len(reviews):
        issues.append(f"tổng n_batch {int(fresh['n_batch'].sum()):,} != số review {len(reviews):,}")
    if int(fresh["n_observed"].iloc[-1]) != len(reviews):
        issues.append("mốc cuối không quan sát hết dữ liệu")
    # mỗi review thuộc đúng một lô: lô theo TV1 khớp n_batch
    per = decision_tv1(reviews["timestamp"], freq).value_counts()
    n_batch = fresh.set_index(pd.to_datetime(fresh["cutoff"]))["n_batch"]
    if not per.reindex(n_batch.index).fillna(0).astype(int).equals(n_batch.astype(int)):
        issues.append("phân lô của review không khớp n_batch")
    stored_match = None
    if stored is not None:
        cols = ["snapshot_id", "n_observed", "n_batch"]
        stored_match = bool(stored[cols].reset_index(drop=True).astype(str)
                            .equals(fresh[cols].reset_index(drop=True).astype(str)))
        if not stored_match:
            issues.append("snapshots.parquet đã lưu khác bảng tính lại (cần ingest lại)")
    return {"ok": not issues, "issues": issues, "n_snapshots": len(fresh), "stored_matches": stored_match,
            "first_cutoff": str(cut.iloc[0].date()), "last_cutoff": str(cut.iloc[-1].date())}


def audit_decision_points(reviews: pd.DataFrame, freq: str = "W") -> dict:
    ts = reviews["timestamp"]
    d = {"TV1": decision_tv1(ts, freq).dt.normalize(), "TV3": decision_tv3(ts, freq).dt.normalize(),
         "TV5": decision_tv5(ts, freq).dt.normalize()}
    if freq == "W":
        d["TV4"] = decision_tv4(ts).dt.normalize()
    ref = d["TV1"].to_numpy()
    mism = {k: int((v.to_numpy() != ref).sum()) for k, v in d.items() if k != "TV1"}
    after = int((ref < _naive(ts).dt.normalize().to_numpy()).sum())       # mốc quyết định trước review
    return {"ok": all(v == 0 for v in mism.values()) and after == 0, "mismatch_vs_TV1": mism,
            "decision_before_review": after, "n_reviews": len(ts)}


def audit_split(reviews: pd.DataFrame, cfg: dict) -> dict:
    from src.temporal_split import temporal_train_val_test_split, verify_no_leakage
    sp, freq = cfg["split"], cfg["snapshot_freq"]
    df = reviews.copy()
    df["label"] = df["label"].astype(int)
    tr, va, te, _ = temporal_train_val_test_split(
        df, train_ratio=sp["train_ratio"], val_ratio=sp["val_ratio"], test_ratio=sp["test_ratio"],
        snapshot_freq=freq, align_boundary=sp["align_boundary"])
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        no_leak = bool(verify_no_leakage(tr, va, te, strict_boundary=sp["align_boundary"]))
    # mốc lô tính trên TOÀN lát để ba tập dùng chung một lưới mốc
    allc = decision_tv1(reviews["timestamp"], freq)
    pos = {n: allc.loc[reviews["review_id"].isin(x["review_id"])] for n, x in (("train", tr), ("val", va), ("test", te))}
    sep_tv = bool(pos["train"].max() < pos["val"].min())
    sep_vt = bool(pos["val"].max() < pos["test"].min())
    n = len(reviews)
    return {"ok": no_leak and sep_tv and sep_vt, "verify_no_leakage": no_leak,
            "train_val_in_different_batches": sep_tv, "val_test_in_different_batches": sep_vt,
            "n": {"train": len(tr), "val": len(va), "test": len(te)},
            "ratio": {"train": len(tr) / n, "val": len(va) / n, "test": len(te) / n},
            "train_end": str(tr["timestamp"].max().date()), "val_start": str(va["timestamp"].min().date()),
            "val_end": str(va["timestamp"].max().date()), "test_start": str(te["timestamp"].min().date()),
            "last_train_batch": str(pos["train"].max().date()), "first_val_batch": str(pos["val"].min().date())}


def audit_group_versions(reviews: pd.DataFrame, versions: list[dict], freq: str = "W") -> dict:
    cut = set(pd.DatetimeIndex(make_cutoffs(_naive(reviews["timestamp"]), freq)).normalize())
    mt = [pd.Timestamp(v["mined_through"]).tz_localize(None) if pd.Timestamp(v["mined_through"]).tzinfo
          else pd.Timestamp(v["mined_through"]) for v in versions]
    off = sum(1 for m in mt if m.normalize() not in cut or m != m.normalize())
    return {"ok": off == 0, "n_versions": len(versions), "off_grid": off}


def invariance_cutoffs(reviews: pd.DataFrame, n: int, freq: str = "W", exclude=()) -> list[pd.Timestamp]:
    """n mốc snapshot trải đều theo SỐ REVIEW (không theo thời gian: đầu dòng thời gian rất thưa)."""
    dec = decision_tv1(reviews["timestamp"], freq).sort_values().to_numpy()
    qs = [(i + 1) / (n + 1) for i in range(n)]
    picks = sorted({pd.Timestamp(dec[int(q * (len(dec) - 1))]) for q in qs})
    ex = {pd.Timestamp(e).normalize() for e in exclude}
    return [p for p in picks if p.normalize() not in ex]


def time_of_day_demo(freq: str = "W") -> pd.DataFrame:
    """Hai review cùng Chủ nhật 2014-06-01: 00:00 và 15:00, cộng một review thứ Hai để mốc tuần sau tồn tại."""
    ts = pd.Series(pd.to_datetime(["2014-05-26 09:00", "2014-06-01 00:00", "2014-06-01 15:00", "2014-06-02 10:00"]))
    out = pd.DataFrame({"timestamp": ts,
                        "TV1 (make_cutoffs)": decision_tv1(ts, freq),
                        "TV3 (lsh_similarity)": decision_tv3(ts, freq),
                        "TV5 (assign_snapshot_cutoff)": decision_tv5(ts, freq),
                        "TV4 (group-temporal.mjs)": decision_tv4(ts)})
    return out.iloc[1:3].reset_index(drop=True)
