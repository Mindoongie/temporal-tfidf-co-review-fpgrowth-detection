"""TV2 · GĐ3 — Coverage của nhóm FP-Growth, B2 vs B3 theo lịch sử user, quét tham số giao dịch (chỉ Validation).

    python scripts/tv2_stage3_sweep.py          # min_support 2..5, cửa sổ 14/56 ngày, trần 50/100/400/không trần
    python scripts/tv2_stage3_sweep.py --min-support 3 4 --window-days --max-tx-size --models lightgbm --no-temporal

Quét từng tham số một (one-at-a-time) quanh cấu hình mặc định của configs/default.yaml (mục `mining`):
`min_support` (số giao dịch chung), `window_days` (độ rộng cửa sổ giao dịch) và `max_tx_size` (trần số user mỗi
giao dịch; 0 = không trần). Hai tham số còn lại giữ ở giá trị mặc định.

Cấu hình lấy từ configs/pipeline.yaml (giống run_pipeline.py): split của TV5, B1 của TV5, B2 = B1 + pair_,
B3 = B1 + pair_ + fpg_ + gcs_ + tmp_ (định nghĩa của pipeline). Thêm biến thể B3_fpg = B1 + pair_ + fpg_ + gcs_
(không có tmp_ của TV4) để tách riêng đóng góp của nhóm FP-Growth.

Giao thức:
  * Chỉ dùng review có timestamp <= cuối Validation. Test không được đọc vào bất kỳ bước nào.
    Cắt như vậy không đổi đặc trưng của Train/Val vì mọi stage đã qua kiểm tra bất biến tương lai.
  * Mỗi cấu hình được khai phá trong MỘT TIẾN TRÌNH CON riêng, nên Peak RSS đo được là của riêng cấu hình đó.
    Kết quả khai phá được cache trong outputs/tv2_stage3/<dataset>/ms<S>_w<W>_tx<T>/.
  * Lịch sử user của review r = (u, t): số review của u ở các lô trước lô của r (mốc ra quyết định snapshot_freq),
    tức là phần lịch sử đã quan sát được lúc chấm r. "Ít lịch sử" khi số đó < --history-threshold (mặc định 3).
  * Coverage review = tỷ lệ review Val có fpg_has_group = 1. Coverage user = tỷ lệ user có review trong Val
    và có ít nhất một review Val được gắn nhóm. Cận trên = tỷ lệ review Val mà user đã có >= min_support review
    tính tới mốc ra quyết định (điều kiện cần để thuộc một nhóm có support >= min_support).
  * ΔAP = AP(B3) - AP(B2) trên cùng tập review, khoảng tin cậy 95% bằng bootstrap ghép cặp.

Ghi ra outputs/tv2_stage3/<dataset>/ (sweep.csv, segments.csv) và reports/tv2_stage3_<dataset>.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import _bootstrap  # noqa: F401
from drm.config import PROJECT_ROOT, resolve
from drm.pipeline import LABELS, _matrix, load_reviews, log
from drm.snapshot import make_cutoffs

for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEGMENTS = ("all", "few", "many")


# --------------------------------------------------------------------------- cấu hình
def load_cfg(path: str) -> dict:
    return yaml.safe_load(open(resolve(path), encoding="utf-8"))


TX_KEYS = ("min_support", "window_days", "max_tx_size")


def base_tx(cfg: dict) -> dict:
    return yaml.safe_load(open(resolve(cfg["stages"]["groups"]["tx_config"]), encoding="utf-8"))["mining"]


def tag(c: dict) -> str:
    return f"ms{c['min_support']}_w{c['window_days']:g}_tx{c['max_tx_size'] or 'none'}"


def label(c: dict) -> str:
    return f"s={c['min_support']} · w={c['window_days']:g} · tx={c['max_tx_size'] or '∞'}"


def mining_cfg(cfg: dict, c: dict):
    from drm.stages.groups import MiningConfig
    g = cfg["stages"]["groups"]
    tx = dict(base_tx(cfg), **{k: c[k] for k in TX_KEYS})
    opt = {k: g[k] for k in ("itemsets", "time_budget_s", "max_rss_mb", "max_itemsets") if k in g}
    return MiningConfig(mining_freq=g.get("mining_freq", cfg["snapshot_freq"]), min_size=g["min_size"],
                        max_len=g["max_len"], max_groups=g["max_groups"], min_history_days=g["min_history_days"],
                        tx=tx, **opt)


def keep_awake() -> None:
    """Windows: không cho máy ngủ khi script đang chạy (đo thời gian sẽ sai nếu máy ngủ giữa chừng). Chỉ có hiệu lực
    trong vòng đời tiến trình, không sửa cài đặt nguồn điện."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def peak_rss_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)          # Windows
    if peak is None:
        import resource                            # Linux: ru_maxrss tính bằng KB
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return peak / 2 ** 20


def observed_until(cfg: dict, val_end: str) -> pd.DataFrame:
    r = load_reviews(cfg)
    return r[r["timestamp"] <= pd.Timestamp(val_end)].reset_index(drop=True)


# --------------------------------------------------------------------------- tiến trình con: khai phá
def mine_child(cfg_path: str, c: dict, val_end: str, out: Path, key: str) -> None:
    from dataclasses import asdict
    from drm.leakcheck import check_group_versions
    from drm.stages.groups import mine_group_versions
    from rmd.tv2.mining import MiningBudgetExceeded

    cfg = load_cfg(cfg_path)
    r = observed_until(cfg, val_end)
    r = r.drop(columns=[c for c in LABELS if c in r.columns])
    mcfg = mining_cfg(cfg, c)
    stats: list = []
    meta = {"key": key, **c, "mining_config": asdict(mcfg), "n_reviews": len(r)}
    t = time.perf_counter()
    try:
        versions = mine_group_versions(r, mcfg, stats_out=stats)
        meta.update(status="ok", n_checked=check_group_versions(versions, r))
        (out / "group_versions.json").write_text(json.dumps(versions), encoding="utf-8")
    except MiningBudgetExceeded as e:
        meta.update(status="failed", error=str(e), failed_cutoff_index=len(stats))
    meta.update(seconds_total=round(time.perf_counter() - t, 2), peak_rss_mb=round(peak_rss_mb(), 1))
    pd.DataFrame(stats).to_csv(out / "mining_stats.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_mining(cfg_path: str, cfg: dict, c: dict, val_end: str, n_obs: int, out_root: Path, force: bool,
               timeout: int) -> dict:
    from dataclasses import asdict
    out, name = out_root / tag(c), label(c)
    legacy = out_root / f"ms{c['min_support']}"        # cache của bản chỉ quét min_support
    if not out.exists() and legacy.exists():
        legacy.rename(out)
    out.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps([asdict(mining_cfg(cfg, c)), val_end, n_obs, cfg["data"]],
                                  sort_keys=True, default=str).encode()).hexdigest()[:16]
    mp = out / "meta.json"
    if not force and mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("key") == key:
            log(f"  {name}: dùng kết quả khai phá đã cache ({meta['status']})")
            return meta
    log(f"  {name}: khai phá trong tiến trình con ...")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--pipeline", cfg_path, "--_mine", json.dumps(c),
           "--_val-end", val_end, "--_out", str(out), "--_key", key]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        meta = {"key": key, **c, "status": "timeout", "error": f"khai phá quá {timeout}s",
                "seconds_total": round(time.perf_counter() - t, 1), "peak_rss_mb": np.nan}
        mp.write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
        (out / "mining_stats.csv").write_text("", encoding="utf-8")
        log(f"  {name}: QUÁ THỜI GIAN ({timeout}s)")
        return meta
    if p.returncode != 0 or not mp.exists():
        raise RuntimeError(f"tiến trình khai phá {name} lỗi (exit {p.returncode}):\n{p.stderr[-3000:]}")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    log(f"  {name}: {meta['status']} sau {meta['seconds_total']}s, peak RSS {meta['peak_rss_mb']} MB")
    return meta


# --------------------------------------------------------------------------- lịch sử user
def history_counts(obs: pd.DataFrame, freq: str) -> pd.DataFrame:
    """n_prior: số review của user ở các lô TRƯỚC lô của review; n_through: tính cả lô hiện tại."""
    cut = make_cutoffs(obs["timestamp"], freq)
    ts = pd.to_datetime(obs["timestamp"]).dt.normalize().values
    dec = cut.values[np.searchsorted(cut.values, ts, side="left")]
    d = pd.DataFrame({"review_id": obs["review_id"].values, "user_id": obs["user_id"].values, "decision": dec})
    per = d.groupby(["user_id", "decision"]).size().rename("n_batch").reset_index()
    per["n_through"] = per.groupby("user_id")["n_batch"].cumsum()
    per["n_prior"] = per["n_through"] - per["n_batch"]
    return d.merge(per, on=["user_id", "decision"], how="left")[["review_id", "n_prior", "n_through"]]


# --------------------------------------------------------------------------- đánh giá
def ap(y, p) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def boot_delta_ap(y, P2: list, P3: list, n_boot: int, seed: int) -> tuple[float, float]:
    """CI 95% của ΔAP trung bình qua các seed (P2[k], P3[k] là dự đoán của seed k), bootstrap ghép cặp theo review."""
    rng = np.random.default_rng(seed)
    n, out = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            out.append(np.mean([ap(y[i], p3[i]) - ap(y[i], p2[i]) for p2, p3 in zip(P2, P3)]))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


GROUP_PREFIXES = ("fpg_", "gcs_")


def fit_predict(xtr, ytr, xva, model: str, params: dict) -> tuple[np.ndarray, float]:
    """Trả về (xác suất trên Val, số lần tách nhánh trên cột fpg_/gcs_ — chỉ LightGBM, LR trả NaN)."""
    from src.models.baseline import predict_baseline, train_baseline
    md = train_baseline(xtr, ytr, model_type=model, model_params=params)
    splits = np.nan
    if model == "lightgbm":
        imp = md["model"].booster_.feature_importance(importance_type="split")
        splits = float(sum(v for c, v in zip(md["feature_names"], imp) if c.startswith(GROUP_PREFIXES)))
    return np.asarray(predict_baseline(md, xva)), splits


# --------------------------------------------------------------------------- báo cáo
def fmt(x, nd=4):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def pct(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}%"


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def dap_str(r) -> str:
    sd = "" if np.isnan(r["d_ap_sd"]) else f" ± {r['d_ap_sd']:.4f}"
    return f"{r['d_ap']:+.4f}{sd} [{r['d_ap_lo']:+.4f}, {r['d_ap_hi']:+.4f}]"


def write_report(path: Path, ds: str, info: dict, sweep: pd.DataFrame, seg: pd.DataFrame, models: list[str],
                 thr: int, with_tmp: bool, n_boot: int, seeds: list[int], lab: pd.DataFrame) -> None:
    g = info["groups_cfg"]
    md = [f"# TV2 · GĐ3 — Coverage nhóm FP-Growth, B2 vs B3 theo lịch sử user, quét tham số giao dịch — {ds}", "",
          f"- Dữ liệu dùng: {info['n_obs']:,} review có timestamp <= cuối Validation ({info['val_end'][:10]}). "
          f"Train {info['n_train']:,} review, Validation {info['n_val']:,} review. **Không dùng Test để huấn luyện hoặc chấm điểm.** GCS dùng hàm `compute_official_gcs_features` của TV3.",
          f"- Giao dịch `{info['tx']['transaction_mode']}`, xử lý giao dịch quá hot `{info['tx']['hot_strategy']}`. "
          f"Cấu hình mặc định **{info['default_label']}** (`min_support` giao dịch chung, cửa sổ `w` ngày, trần `tx` "
          "user mỗi giao dịch; ∞ = không trần). Quét từng tham số một, hai tham số còn lại giữ mặc định. "
          f"Khai phá tập `{g['itemsets']}`, mốc `{g.get('mining_freq', 'W')}`, "
          f"`min_size` = {g['min_size']}, `max_len` = {g['max_len']}, `max_groups` = {g['max_groups']}/mốc, giới hạn "
          f"{g['time_budget_s']}s, {g['max_rss_mb']} MB và {g['max_itemsets']:,} tập đóng mỗi mốc.",
          f"- Mô hình: {', '.join(models)} với tham số của TV5 (config/config.yaml), huấn luyện trên Train, chấm trên "
          f"Validation. B2 = B1 + `pair_`. B3 = B2 + `fpg_` + `gcs_`" + (" + `tmp_` (TV4)" if with_tmp else "")
          + "." + (" B3_fpg = B2 + `fpg_` + `gcs_` (không có `tmp_`)." if with_tmp else ""),
          f"- Lịch sử user của một review: số review của user đó ở các lô trước lô của review. "
          f"**Ít lịch sử** khi số đó < {thr}, **nhiều lịch sử** khi >= {thr}. "
          f"Trên Validation: ít lịch sử {info['n_few']:,} review ({pct(info['n_few'] / info['n_val'])}, "
          f"tỷ lệ bị lọc {pct(info['pos_few'])}), nhiều lịch sử {info['n_many']:,} review "
          f"(tỷ lệ bị lọc {pct(info['pos_many'])}).",
          f"- Seed: LightGBM huấn luyện với {len(seeds)} seed ({', '.join(map(str, seeds))}; `subsample`/"
          "`colsample_bytree` < 1 nên kết quả đổi theo seed). LR (lbfgs) tất định nên chỉ chạy một lần. "
          "Mọi AP/AUC/ΔAP là trung bình qua các seed; `± x` là độ lệch chuẩn giữa các seed (nhiễu huấn luyện); "
          f"`[lo, hi]` là CI 95% bootstrap ghép cặp theo review ({n_boot} lần) của ΔAP trung bình (nhiễu lấy mẫu Val).",
          "- Nhãn Validation chỉ dùng để so sánh cấu hình. Đây là bước chọn tham số của GĐ3, Test để dành cho GĐ4.",
          ""]

    md += ["## 1. Coverage và tài nguyên theo cấu hình", "",
           "Cận trên: tỷ lệ review Val mà user đã có >= `min_support` review tới mốc ra quyết định. Đây là điều kiện "
           "cần để thuộc một nhóm có support >= `min_support`, nên Coverage review không thể vượt nó.", ""]
    t1 = pd.DataFrame({
        "Cấu hình": sweep["config"],
        "Trạng thái": sweep["status"],
        "Giao dịch (mốc cuối)": sweep["n_tx_last"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}"),
        "Phiên bản nhóm": sweep["n_versions"],
        "Nhóm khác nhau": sweep["n_groups"],
        "User từng thuộc nhóm": sweep["n_users_in_groups"],
        "Coverage review Val": sweep["cov_review"].map(pct),
        "Cận trên": sweep["cov_ub"].map(pct),
        "Coverage review (ít LS)": sweep["cov_review_few"].map(pct),
        "Coverage review (nhiều LS)": sweep["cov_review_many"].map(pct),
        "Coverage user Val": sweep["cov_user"].map(pct),
        "Coverage review Train": sweep["cov_train"].map(pct),
        "Khai phá (s)": sweep["seconds_total"].map(lambda x: fmt(x, 1)),
        "Riêng LCM (s)": sweep["seconds_lcm"].map(lambda x: fmt(x, 1)),
        "Mốc chậm nhất (s)": sweep["seconds_max_cutoff"].map(lambda x: fmt(x, 2)),
        "Peak RSS (MB)": sweep["peak_rss_mb"].map(lambda x: fmt(x, 0)),
        "Gộp fpg_/gcs_ (s)": sweep["seconds_group_features"].map(lambda x: fmt(x, 1)),
    })
    md += [table(t1), ""]
    fails = sweep[sweep["status"] != "ok"]
    for row in fails.itertuples():
        md += [f"- {row.config} **thất bại**: {row.error}"]
    if len(fails):
        md += [""]
    md += ["`Khai phá` gồm dựng giao dịch ở mọi mốc và LCM, đo trong một tiến trình con riêng cho từng cấu hình. "
           "`Peak RSS` là đỉnh bộ nhớ của tiến trình con đó, gồm cả nạp dữ liệu. "
           "`Giao dịch (mốc cuối)` là số giao dịch đủ điều kiện đưa vào LCM ở mốc khai phá cuối.", ""]

    md += ["## 2. Hiệu năng trên toàn Validation theo cấu hình", ""]
    variants = [v for v in ("B3", "B3_fpg") if v in seg["variant"].unique()]
    for m in models:
        s_all = seg[(seg["model"] == m) & (seg["segment"] == "all")]
        rows = []
        for ms, grp in s_all.groupby("config", sort=False):
            row = {"Cấu hình": ms, "AP B2": fmt(grp["ap_b2"].iloc[0])}
            for v in variants:
                gv = grp[grp["variant"] == v]
                if len(gv):
                    r = gv.iloc[0]
                    row[f"AP {v}"] = fmt(r["ap_b3"])
                    row[f"ΔAP {v} ± sd seed [CI 95%]"] = dap_str(r)
                    row[f"AUC {v}"] = fmt(r["auc_b3"])
                    if m == "lightgbm":
                        row[f"Tách nhánh fpg_/gcs_ ({v})"] = fmt(r["group_splits"], 1)
            row["AUC B2"] = fmt(grp["auc_b2"].iloc[0])
            rows.append(row)
        if rows:
            md += [f"**{m}**", "", table(pd.DataFrame(rows)), ""]
    if "lightgbm" in models:
        md += ["`Tách nhánh fpg_/gcs_`: tổng số lần LightGBM tách nhánh trên các cột `fpg_*`/`gcs_*` (trung bình qua "
               "seed, trên tổng 200 cây). Số này gần 0 nghĩa là mô hình gần như không dùng bằng chứng nhóm, và chênh "
               "lệch B3 − B2 khi đó chủ yếu đến từ việc thêm cột làm đổi tập cột được lấy mẫu (`colsample_bytree`).", ""]

    md += ["## 3. B2 vs B3 theo nhóm lịch sử", "",
           "ΔAP = AP(B3) − AP(B2) trên cùng tập review. Khoảng CI chứa 0, hoặc |ΔAP| không lớn hơn rõ so với độ lệch "
           "chuẩn giữa các seed, nghĩa là chưa phân biệt được với nhiễu.", ""]
    for m in models:
        for v in variants:
            sv = seg[(seg["model"] == m) & (seg["variant"] == v) & (seg["segment"] != "all")]
            if not len(sv):
                continue
            t3 = pd.DataFrame({
                "Cấu hình": sv["config"],
                "Nhóm": sv["segment"].map({"few": f"ít LS (<{thr})", "many": f"nhiều LS (>={thr})"}),
                "Số review": sv["n"].map(lambda x: f"{x:,}"),
                "Tỷ lệ bị lọc": sv["pos_rate"].map(pct),
                "Coverage": sv["coverage"].map(pct),
                "AP B2": sv["ap_b2"].map(fmt), f"AP {v}": sv["ap_b3"].map(fmt),
                "ΔAP ± sd seed [CI 95%]": [dap_str(r) for _, r in sv.iterrows()],
                "AUC B2": sv["auc_b2"].map(fmt), f"AUC {v}": sv["auc_b3"].map(fmt),
            })
            md += [f"**{m} · {v}**", "", table(t3), ""]

    md += ["## 4. Bằng chứng nhóm theo nhãn (chỉ mô tả)", "",
           "Tỷ lệ bị lọc của review có nhóm (`fpg_has_group = 1`) so với review không có nhóm, tách Train và "
           "Validation. Bảng này chỉ để giải thích kết quả mô hình, không dùng để chọn tham số.", ""]
    t4 = pd.DataFrame({
        "Cấu hình": lab["config"], "Tập": lab["split"],
        "Review có nhóm": lab["n_group"].map(lambda x: f"{x:,}"),
        "Bị lọc (có nhóm)": lab["rate_group"].map(pct),
        "Bị lọc (không nhóm)": lab["rate_nogroup"].map(pct),
    })
    md += [table(t4), ""]

    md += ["## 5. Nhận xét", ""] + remarks(info, sweep, seg, lab, models, thr)
    path.write_text("\n".join(md), encoding="utf-8")


def remarks(info: dict, sweep: pd.DataFrame, seg: pd.DataFrame, lab: pd.DataFrame, models: list[str],
            thr: int) -> list[str]:
    """Các nhận xét sinh từ số liệu (không viết tay), để báo cáo luôn khớp với lần chạy."""
    out = []
    ok = sweep[sweep["status"] == "ok"].set_index("config")
    d0, s0 = info["default_label"], info["tx"]["min_support"]
    if d0 in ok.index:
        r = ok.loc[d0]
        out.append(f"1. **Coverage thấp hơn cận trên rất nhiều.** Với cấu hình mặc định ({d0}), chỉ "
                   f"{pct(r['cov_review'])} review Val được gắn nhóm, trong khi {pct(r['cov_ub'])} review có user đủ "
                   f"{s0} review. Có đủ review chưa đủ: user còn phải review cùng sản phẩm, cùng cửa sổ "
                   f"{info['tx']['window_days']} ngày với cùng những người khác ít nhất {s0} lần. Coverage cao nhất "
                   f"trong lần quét là {pct(ok['cov_review'].max())} ({ok['cov_review'].idxmax()}).")

    flips = []
    for s, g in lab.groupby("config", sort=False):
        tr, va = g[g["split"] == "Train"].iloc[0], g[g["split"] == "Val"].iloc[0]
        if min(tr["n_group"], va["n_group"]) < 30:
            continue
        d_tr, d_va = tr["rate_group"] - tr["rate_nogroup"], va["rate_group"] - va["rate_nogroup"]
        if np.sign(d_tr) != np.sign(d_va):
            flips.append(f"{s}: Train {pct(tr['rate_group'])} vs {pct(tr['rate_nogroup'])}, "
                         f"Val {pct(va['rate_group'])} vs {pct(va['rate_nogroup'])}")
    if flips:
        out.append("2. **Bằng chứng nhóm đổi chiều giữa Train và Val** (tỷ lệ bị lọc có nhóm vs không nhóm): "
                   + "; ".join(flips) + ". Mô hình học từ Train nên học sai chiều so với Val. Đây là lý do có thể "
                   "giải thích việc B3 không vượt B2, dù trên Val review có nhóm thực sự bị lọc nhiều hơn.")
    else:
        out.append("2. Không thấy bằng chứng nhóm đổi chiều giữa Train và Val (chỉ xét cấu hình có >= 30 review có "
                   "nhóm ở cả hai tập).")

    sig = seg[(seg["d_ap_lo"] > 0) | (seg["d_ap_hi"] < 0)]
    if len(sig):
        items = [f"{r.model} · {r.variant} · {r.config} · "
                 f"{ {'all': 'toàn Val', 'few': 'ít LS', 'many': 'nhiều LS'}[r.segment] }: ΔAP {r.d_ap:+.4f}"
                 for r in sig.itertuples()]
        n_pos = int((sig["d_ap_lo"] > 0).sum())
        out.append(f"3. **CI 95% không chứa 0 ở {len(sig)} / {len(seg)} dòng** ({n_pos} dương, {len(sig) - n_pos} "
                   "âm): " + "; ".join(items) + f". Với {len(seg)} phép so sánh ở mức 95%, chỉ do ngẫu nhiên đã có thể "
                   f"có khoảng {0.05 * len(seg):.0f} dòng nằm ngoài CI, nên các dòng lẻ (nhất là ở nhóm nhiều lịch sử, "
                   "chỉ khoảng 50 review bị lọc) không đủ làm bằng chứng; chỉ đáng chú ý khi một hướng lặp lại nhất "
                   "quán qua nhiều cấu hình và mô hình.")
    else:
        out.append(f"3. **Không dòng nào trong {len(seg)} dòng có CI 95% của ΔAP loại trừ 0.**")
    has_ub = (seg["segment"] == "few") & (seg["d_ap_lo"] > 0)
    out.append(f"   Giả thuyết \"bằng chứng nhóm giúp tài khoản ít lịch sử (< {thr} review trước đó)\" "
               + ("có ủng hộ ở: " + ", ".join(f"{r.model} · {r.variant} · {r.config}"
                                              for r in seg[has_ub].itertuples()) + "." if has_ub.any()
                  else "**không được xác nhận** trên nhãn Yelp ở cấu hình nào."))

    lg = seg[seg["model"] == "lightgbm"]
    if len(lg) and lg["d_ap_sd"].notna().any():
        a = lg[lg["segment"] == "all"]
        out.append(f"4. **Nhiễu huấn luyện cùng cỡ với hiệu ứng.** Trên toàn Val, độ lệch chuẩn ΔAP giữa các seed "
                   f"của LightGBM là {a['d_ap_sd'].min():.4f}–{a['d_ap_sd'].max():.4f}, trong khi |ΔAP| trung bình "
                   f"là {a['d_ap'].abs().min():.4f}–{a['d_ap'].abs().max():.4f}. CI bootstrap chỉ phản ánh nhiễu lấy "
                   "mẫu Val, nên một lần chạy một seed không đủ để kết luận về chênh lệch cỡ này.")
        f = lg[(lg["variant"] == "B3_fpg") & (lg["segment"] == "all")] if (lg["variant"] == "B3_fpg").any() \
            else lg[lg["segment"] == "all"]
        sp = "; ".join(f"{r.config}: {r.group_splits:.1f}" for r in f.itertuples())
        out.append(f"5. **LightGBM dùng bằng chứng nhóm rất ít.** Số lần tách nhánh trên cột `fpg_`/`gcs_` "
                   f"(trung bình qua seed, trên 200 cây): {sp}. Tỷ lệ review Train có nhóm: "
                   + "; ".join(f"{s}: {pct(r.cov_train)}" for s, r in ok.iterrows())
                   + " review có nhóm. Cột gần như luôn bằng 0 và trên Train lại đi kèm tỷ lệ bị lọc thấp hơn (mục 4), "
                   "nên tách nhánh theo nó hầu như không giảm được loss.")

    if "val_burst_nonzero" in info:
        out.append(f"6. **B3 của pipeline trộn hai loại tín hiệu.** Các cột `tmp_burst_*` của TV4 khác 0 trên "
                   f"{pct(info['val_burst_nonzero'])} review Val và không phụ thuộc nhóm, trong khi chỉ "
                   f"{pct(info['val_tmp_group'])} review Val có `tmp_group_count` > 0 (ở {d0}). "
                   "Vì vậy chênh lệch B3 − B3_fpg phần lớn là đóng góp của burst. Khi làm Ablation (TV4) nên tách "
                   "burst khỏi GTW/GD/GETF.")

    best_pos = seg[(seg["segment"] == "all") & (seg["d_ap_lo"] > 0)]
    if best_pos.empty:
        out.append(f"7. **Gợi ý.** Không cấu hình nào làm B3 vượt B2 có ý nghĩa trên toàn Val, nên không chọn "
                   "tham số giao dịch theo AP trên nhãn Yelp. Nên chọn theo Coverage và tài nguyên, kết hợp với Candidate "
                   "Recall trên dữ liệu bơm của TV5, vì nhãn Yelp là nhãn bộ lọc gần đúng và hầu như không có tín "
                   "hiệu nhóm ở dạng mô hình học được.")
    else:
        out.append("7. **Gợi ý.** Cấu hình có ΔAP dương có ý nghĩa trên toàn Val: "
                   + ", ".join(f"{r.model} · {r.variant} · {r.config}"
                               for r in best_pos.itertuples())
                   + ". Cần đối chiếu thêm với Candidate Recall trên dữ liệu bơm của TV5 trước khi chốt.")
    out += param_effects(sweep, info)
    import re
    k = 0
    for i, line in enumerate(out):            # đánh số lại vì có mục bị bỏ khi thiếu dữ liệu
        if re.match(r"^\d+\. ", line):
            k += 1
            out[i] = re.sub(r"^\d+\. ", f"{k}. ", line)
    return out + [""]


def param_effects(sweep: pd.DataFrame, info: dict) -> list[str]:
    """Nhận xét 8: tác động của từng tham số giao dịch lên Coverage và thời gian (quét từng tham số một)."""
    d = {k: info["tx"][k] for k in TX_KEYS}
    names = {"min_support": "`min_support`", "window_days": "Độ rộng cửa sổ", "max_tx_size": "Trần `max_tx_size`"}
    lines = []
    for k in TX_KEYS:
        others = [o for o in TX_KEYS if o != k]
        fam = sweep[np.logical_and.reduce([sweep[o].fillna(0) == (d[o] or 0) for o in others])]
        if fam[k].nunique() < 2:
            continue
        parts = []
        for r in fam.sort_values(k, key=lambda x: x.fillna(0).replace(0, np.inf)).itertuples():
            v = getattr(r, k)
            vs = "∞" if v is None or pd.isna(v) or v == 0 else f"{v:g}"
            if r.status == "ok":
                parts.append(f"{vs}: Coverage {pct(r.cov_review)}, khai phá {r.seconds_total:.0f}s, "
                             f"{r.peak_rss_mb:.0f} MB")
            else:
                parts.append(f"{vs}: **thất bại** ({r.error})")
        lines.append(f"   - {names[k]}: " + "; ".join(parts) + ".")
    if not lines:
        return []
    # Các cấu hình cho ra đúng cùng tập nhóm với mặc định: chênh lệch thời gian giữa chúng là nhiễu đo
    okk = sweep[sweep["status"] == "ok"]
    base = okk[okk["config"] == info["default_label"]]
    if len(base):
        b = base.iloc[0]
        same = okk[(okk["n_versions"] == b["n_versions"]) & (okk["n_groups"] == b["n_groups"])
                   & (okk["cov_review"] == b["cov_review"])]
        if len(same) >= 2:
            lo, hi = same["seconds_total"].min(), same["seconds_total"].max()
            lines.append(f"   - Lưu ý về thời gian: {', '.join(same['config'])} cho ra đúng cùng tập nhóm (trần không "
                         f"có tác dụng vì không giao dịch nào vượt trần), vậy mà thời gian khai phá dao động "
                         f"{lo:.0f}–{hi:.0f}s. Các cấu hình được đo ở những lần chạy khác nhau, máy có tải khác nhau, "
                         f"nên chênh lệch thời gian dưới khoảng {hi / lo - 1:.0%} là nhiễu đo, không phải tác động của "
                         "tham số. Peak RSS ổn định hơn nhiều.")
    return ["8. **Tác động của từng tham số giao dịch** (các tham số khác giữ mặc định):"] + lines


# --------------------------------------------------------------------------- chính
def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--pipeline", default="configs/pipeline.yaml")
    ap_.add_argument("--min-support", type=int, nargs="*", default=[2, 3, 4, 5])
    ap_.add_argument("--window-days", type=float, nargs="*", default=[14, 56],
                     help="độ rộng cửa sổ giao dịch cần thử (ngoài giá trị mặc định)")
    ap_.add_argument("--max-tx-size", type=int, nargs="*", default=[50, 100, 400, 0],
                     help="trần số user mỗi giao dịch cần thử; 0 = không trần")
    ap_.add_argument("--models", nargs="+", default=None, help="mặc định: model.types trong pipeline.yaml")
    ap_.add_argument("--history-threshold", type=int, default=3)
    ap_.add_argument("--no-temporal", action="store_true", help="bỏ tmp_ của TV4 khỏi B3")
    ap_.add_argument("--n-boot", type=int, default=300)
    ap_.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                     help="seed của LightGBM (LR tất định nên chỉ dùng seed đầu)")
    ap_.add_argument("--force", action="store_true", help="khai phá lại dù đã có cache")
    ap_.add_argument("--mine-timeout", type=int, default=3600, help="giới hạn thời gian khai phá mỗi cấu hình (giây)")
    ap_.add_argument("--_mine", help=argparse.SUPPRESS)
    ap_.add_argument("--_val-end", help=argparse.SUPPRESS)
    ap_.add_argument("--_out", help=argparse.SUPPRESS)
    ap_.add_argument("--_key", help=argparse.SUPPRESS)
    a = ap_.parse_args()
    if a._mine is not None:
        mine_child(a.pipeline, json.loads(a._mine), a._val_end, Path(a._out), a._key)
        return

    keep_awake()
    from src.features.b1_features import B1FeatureExtractor
    from src.temporal_split import temporal_train_val_test_split, verify_no_leakage
    from drm.leakcheck import check_feature_table
    from drm.stages.group_features import group_features
    from rmd.tv2.pairs import pair_features

    cfg = load_cfg(a.pipeline)
    ds, freq, seed = cfg["data"]["dataset"], cfg["snapshot_freq"], cfg["seed"]
    models = a.models or cfg["model"]["types"]
    with_tmp = not a.no_temporal and cfg["stages"]["temporal"].get("enabled", True)
    out_root = PROJECT_ROOT / "outputs" / "tv2_stage3" / ds
    out_root.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    d0 = {k: base_tx(cfg)[k] for k in TX_KEYS}
    d0["max_tx_size"] = d0["max_tx_size"] or 0
    configs = [d0]
    for k, vals in (("min_support", a.min_support), ("window_days", a.window_days), ("max_tx_size", a.max_tx_size)):
        for v in vals:
            c = dict(d0, **{k: int(v) if float(v).is_integer() else v})
            if c not in configs:
                configs.append(c)
    configs.sort(key=lambda c: (c["window_days"] != d0["window_days"], c["max_tx_size"] != d0["max_tx_size"],
                                c["min_support"], c["window_days"], c["max_tx_size"] or 10 ** 9))
    configs = [dict(c, max_tx_size=c["max_tx_size"] or None) for c in configs]

    log("1/5 nạp dữ liệu và chia Train/Val/Test (TV5); bỏ Test")
    df = load_reviews(cfg)
    df["label"] = df["label"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["text"] = df["text"].astype(object).where(df["text"].notna(), "")
    sp = cfg["split"]
    train, val, test, _ = temporal_train_val_test_split(
        df, train_ratio=sp["train_ratio"], val_ratio=sp["val_ratio"], test_ratio=sp["test_ratio"],
        snapshot_freq=freq, align_boundary=sp["align_boundary"])
    if not verify_no_leakage(train, val, test, strict_boundary=sp["align_boundary"]):
        raise RuntimeError("verify_no_leakage thất bại")
    val_end = str(val["timestamp"].max())
    n_test = len(test)
    del test
    obs = df[df["timestamp"] <= pd.Timestamp(val_end)].reset_index(drop=True)
    assert len(obs) == len(train) + len(val)
    nolabel = obs.drop(columns=[c for c in LABELS if c in obs.columns])
    log(f"  Train {len(train):,} | Val {len(val):,} | (Test {n_test:,} không dùng) | cuối Val {val_end[:10]}")

    hist = history_counts(obs, freq).set_index("review_id")
    vh = hist.reindex(val["review_id"])
    few = (vh["n_prior"] < a.history_threshold).to_numpy()
    y_tr, y_va = train["label"].to_numpy(), val["label"].to_numpy()
    seg_mask = {"all": np.ones(len(val), bool), "few": few, "many": ~few}

    log("2/5 B1 (TV5, TF-IDF fit trên Train) và B2 = B1 + pair_")
    tv5 = yaml.safe_load(open(resolve(cfg["model"]["params_from"]), encoding="utf-8"))
    b1c = tv5["features"]["b1"]
    ext = B1FeatureExtractor(tfidf_max_features=b1c["tfidf_max_features"],
                             tfidf_ngram_range=tuple(b1c["tfidf_ngram_range"]), tfidf_min_df=b1c["tfidf_min_df"],
                             tfidf_max_df=b1c["tfidf_max_df"], snapshot_freq=freq,
                             recent_window_days=b1c["recent_window_days"])
    b1_tr, b1_va = ext.fit_transform(train), ext.transform(val, history_df=train)
    t = time.perf_counter()
    pf = pair_features(nolabel, freq)
    check_feature_table(pf, nolabel, require_all=True)
    log(f"  pair_features {time.perf_counter() - t:.1f}s")
    base_tables = {"pairs": pf}
    x2 = (_matrix(b1_tr, train["review_id"], base_tables, ["pair_"]),
          _matrix(b1_va, val["review_id"], base_tables, ["pair_"]))
    def seeds_for(m):
        return a.seeds if m == "lightgbm" else a.seeds[:1]

    def params(m, sd):
        return {**tv5["model"].get(m, {}), **({"random_state": sd} if m == "lightgbm" else {})}

    p_b2 = {}
    for m in models:
        log(f"  huấn luyện B2 · {m} · {len(seeds_for(m))} seed")
        p_b2[m] = [fit_predict(x2[0], y_tr, x2[1], m, params(m, sd))[0] for sd in seeds_for(m)]

    log(f"3/5 khai phá nhóm cho {len(configs)} cấu hình (mỗi cấu hình một tiến trình con)")
    metas = {label(c): run_mining(a.pipeline, cfg, c, val_end, len(obs), out_root, a.force, a.mine_timeout)
             for c in configs}

    tcfg = json.loads(resolve(cfg["stages"]["temporal"]["config"]).read_text(encoding="utf-8-sig"))
    sweep_rows, seg_rows, lab_rows = [], [], []
    y_all = obs.set_index("review_id")["label"]
    tmp_info = {}
    log("4/5 gộp đặc trưng nhóm, huấn luyện B3, đo Coverage")
    for c in configs:
        s, name = c["min_support"], label(c)
        meta, out = metas[name], out_root / tag(c)
        st = pd.read_csv(out / "mining_stats.csv") if (out / "mining_stats.csv").stat().st_size > 2 else pd.DataFrame()
        ub = float((vh["n_through"] >= s).mean())
        row = {"config": name, **c, "status": meta["status"], "error": meta.get("error", ""), "cov_ub": ub,
               "seconds_total": meta["seconds_total"], "peak_rss_mb": meta["peak_rss_mb"],
               "seconds_lcm": float(st["seconds"].sum()) if len(st) else np.nan,
               "seconds_max_cutoff": float(st["seconds"].max()) if len(st) else np.nan,
               "n_cutoffs": len(st), "n_tx_last": float(st["n_tx"].iloc[-1]) if len(st) else np.nan}
        if meta["status"] != "ok":
            sweep_rows.append(row)
            continue
        versions = json.loads((out / "group_versions.json").read_text(encoding="utf-8"))
        vmt = (out / "group_versions.json").stat().st_mtime
        tpath = out / "timing.json"
        timing = json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else {}
        # The version timestamp alone does not invalidate pre-TV3 GCS tables.
        gcs_signature = hashlib.sha256(b"".join((PROJECT_ROOT / path).read_bytes() for path in (
            "src/drm/stages/group_features.py", "src/text_pipeline/lsh_similarity.py",
            "src/text_pipeline/preprocess.py"))).hexdigest()[:16]
        gf_path = out / f"group_features_{gcs_signature}.parquet"
        if gf_path.exists() and gf_path.stat().st_mtime >= vmt and "group_features" in timing:
            gf = pd.read_parquet(gf_path)
        else:
            t = time.perf_counter()
            gf = group_features(nolabel, versions, freq)
            gf.to_parquet(gf_path, index=False)
            timing["group_features"] = round(time.perf_counter() - t, 1)
        check_feature_table(gf, nolabel, require_all=True)
        row["seconds_group_features"] = timing.get("group_features", np.nan)
        tables = {"pairs": pf, "group": gf}
        if with_tmp:
            from drm.stages.temporal_bridge import temporal_group_features
            tp = out / "temporal.parquet"
            if tp.exists() and tp.stat().st_mtime >= vmt:
                tf = pd.read_parquet(tp)
            else:
                t = time.perf_counter()
                tf = temporal_group_features(nolabel, versions, tcfg, weekly=cfg["stages"]["temporal"].get("weekly", False))
                tf.to_parquet(tp, index=False)
                timing["temporal"] = round(time.perf_counter() - t, 1)
            row["seconds_temporal"] = timing.get("temporal", np.nan)
            tables["temporal"] = tf
            tv = tf.set_index("review_id").reindex(val["review_id"]).fillna(0)
            tmp_info[name] = {"val_burst_nonzero": float((tv.filter(like="tmp_burst_") != 0).any(axis=1).mean()),
                           "val_tmp_group": float((tv["tmp_group_count"] > 0).mean())
                           if "tmp_group_count" in tv else np.nan}
        tpath.write_text(json.dumps(timing), encoding="utf-8")

        hg = gf.set_index("review_id")["fpg_has_group"] > 0
        has = hg.reindex(val["review_id"]).to_numpy()
        for split_name, part in (("Train", train), ("Val", val)):
            h, y = hg.reindex(part["review_id"]).to_numpy(), y_all.reindex(part["review_id"]).to_numpy()
            lab_rows.append({"config": label(c), **c, "split": split_name, "n_group": int(h.sum()),
                             "rate_group": float(y[h].mean()) if h.any() else np.nan,
                             "rate_nogroup": float(y[~h].mean())})
        row["cov_train"] = float(hg.reindex(train["review_id"]).mean())
        val_users = pd.Series(val["user_id"].to_numpy())
        row.update(n_versions=len(versions), n_groups=len({v["group_id"] for v in versions}),
                   n_users_in_groups=len({u for v in versions if v["product_ids"] for u in v["user_ids"]}),
                   cov_review=float(has.mean()), cov_review_few=float(has[few].mean()),
                   cov_review_many=float(has[~few].mean()),
                   cov_user=float(val_users[has].nunique() / val_users.nunique()))
        sweep_rows.append(row)

        variants = {"B3": ["pair_", "fpg_", "gcs_", "tmp_"]} if with_tmp else {"B3": ["pair_", "fpg_", "gcs_"]}
        if with_tmp:
            variants["B3_fpg"] = ["pair_", "fpg_", "gcs_"]
        for v, prefixes in variants.items():
            x3 = (_matrix(b1_tr, train["review_id"], tables, prefixes),
                  _matrix(b1_va, val["review_id"], tables, prefixes))
            for m in models:
                log(f"  {name} · {v} · {m} · {len(seeds_for(m))} seed")
                fits = [fit_predict(x3[0], y_tr, x3[1], m, params(m, sd)) for sd in seeds_for(m)]
                P3, splits = [f[0] for f in fits], [f[1] for f in fits]
                for sg in SEGMENTS:
                    k = seg_mask[sg]
                    y, A2, A3 = y_va[k], [p[k] for p in p_b2[m]], [p[k] for p in P3]
                    ap2, ap3 = np.array([ap(y, p) for p in A2]), np.array([ap(y, p) for p in A3])
                    d = ap3 - ap2
                    lo, hi = boot_delta_ap(y, A2, A3, a.n_boot, seed)
                    seg_rows.append({"config": name, **c, "variant": v, "model": m, "segment": sg, "n": int(k.sum()),
                                     "pos_rate": float(y.mean()), "coverage": float(has[k].mean()),
                                     "n_seeds": len(A3), "ap_b2": float(ap2.mean()), "ap_b3": float(ap3.mean()),
                                     "d_ap": float(d.mean()), "d_ap_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                                     "d_ap_min": float(d.min()), "d_ap_max": float(d.max()),
                                     "d_ap_lo": lo, "d_ap_hi": hi,
                                     "auc_b2": float(np.mean([auc(y, p) for p in A2])),
                                     "auc_b3": float(np.mean([auc(y, p) for p in A3])),
                                     "group_splits": float(np.mean(splits)), "n_features": int(x3[0].shape[1])})

    log("5/5 ghi kết quả và báo cáo")
    sweep, seg = pd.DataFrame(sweep_rows), pd.DataFrame(seg_rows)
    for c in ("n_versions", "n_groups", "n_users_in_groups", "cov_review", "cov_review_few", "cov_review_many", "cov_train",
              "cov_user", "seconds_group_features"):
        if c not in sweep:
            sweep[c] = np.nan
    sweep.to_csv(out_root / "sweep.csv", index=False)
    seg.to_csv(out_root / "segments.csv", index=False)
    lab = pd.DataFrame(lab_rows)
    lab.to_csv(out_root / "label_by_group.csv", index=False)
    info = {"n_obs": len(obs), "val_end": val_end, "n_train": len(train), "n_val": len(val),
            "n_few": int(few.sum()), "n_many": int((~few).sum()),
            "pos_few": float(y_va[few].mean()), "pos_many": float(y_va[~few].mean()),
            "groups_cfg": cfg["stages"]["groups"],
            "tx": yaml.safe_load(open(resolve(cfg["stages"]["groups"]["tx_config"]), encoding="utf-8"))["mining"]}
    info["default_label"] = label(dict(d0, max_tx_size=d0["max_tx_size"] or None))
    if info["default_label"] in tmp_info:
        info.update(tmp_info[info["default_label"]])
    rep = PROJECT_ROOT / "reports" / f"tv2_stage3_{ds}.md"
    write_report(rep, ds, info, sweep, seg, models, a.history_threshold, with_tmp, a.n_boot, a.seeds, lab)
    log(f"ghi {rep} và {out_root}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
