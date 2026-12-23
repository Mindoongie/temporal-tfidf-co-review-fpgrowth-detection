"""Chuẩn bị trang "Thử viết review", ghi vào outputs/demo/ (không commit). Sau đó chạy: python scripts/run_demo.py

    python scripts/make_demo.py        # khoảng 5-10 phút

Không train lại mô hình: chỉ fit lại TF-IDF và SVD trên Train (bước 3 không lưu hai bộ này) rồi đối chiếu với feat_text. Chỉ dùng Train và
Validation. Trước khi ghi, cho review Validation có thật đi qua đường chấm trực tiếp; điểm lệch thì dừng.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import shutil

import joblib
import numpy as np
import pandas as pd
from make_features import check_refit

from src.data.config import PROJECT_ROOT
from src.data.dataset import load_features, load_labels, load_reviews
from src.demo.live import DEMO, DuplicateIndex, LiveScorer, behavior_row, text_row, write_graph
from src.eval.metrics import compute_all_metrics
from src.text.near_duplicates import FEATURES as DUPLICATES
from src.text.preprocess import clean_text
from src.text.text_features import TextFeatureExtractor

CHECKS = 300


def presets(x: pd.DataFrame) -> list[dict]:
    """Hồ sơ mẫu lấy theo trung vị của nhóm user tương ứng trên Validation, không tự nghĩ ra."""
    def typical(lo, hi):
        d = x[x["beh_n_reviews"].between(lo, hi)]
        first, last = (int(d[c].median()) for c in ("beh_days_since_first", "beh_days_since_prev"))
        return {"n": int(d["beh_n_reviews"].median()) - 1, "first": max(first, last), "last": last, "habit": "mixed"}
    return [{"id": "new", "name": "Tài khoản mới", "profile": {"n": 0, "first": 0, "last": 0, "habit": "mixed"}},
            {"id": "some", "name": "Thỉnh thoảng viết", "profile": typical(3, 9)},
            {"id": "regular", "name": "Viết lâu năm", "profile": typical(10, np.inf)}]


def replay(s: LiveScorer, r: pd.DataFrame, clean: list[str], x: pd.DataFrame) -> None:
    """Review Validation có thật đi qua đường chấm trực tiếp phải ra đúng đặc trưng và điểm của bước 5."""
    val = np.flatnonzero((r["split"] == "val").to_numpy())
    pick = np.random.default_rng(0).choice(val, CHECKS, replace=False)
    week = r["timestamp"] + pd.to_timedelta(6 - r["timestamp"].dt.dayofweek, unit="D")
    other = [c for c in s.names if c not in DUPLICATES]
    more = 0
    for i in pick:
        t = r.iloc[i]
        near = ((r["product_id"] == t["product_id"]) | (r["user_id"] == t["user_id"])).to_numpy()
        near[i] = False
        # Không cắt theo ngày ở đây: chính hàm đặc trưng phải tự bỏ review sau tuần này
        b = behavior_row(r.loc[near], {k: t[k] for k in ("user_id", "product_id", "timestamp", "rating")} | {"rating": float(t["rating"])})
        at, sim = s.duplicates.find(clean[i])
        at, sim = at[at != i], sim[at != i]
        found = pd.DataFrame({"timestamp": r["timestamp"].to_numpy()[at], "jaccard": sim,
                              "user_id": np.where((r["user_id"].iloc[at] == t["user_id"]).to_numpy(dtype=bool), "writer", "other")})
        live = pd.concat([b, text_row(t["text"], clean[i], s.transform, t["timestamp"], found)], axis=1)
        old = x.iloc[[i]].reset_index(drop=True)
        gap = np.abs(live[other].to_numpy(dtype=float) - old[other].to_numpy(dtype=float))
        same_nan = np.isnan(live[other].to_numpy(dtype=float)) == np.isnan(old[other].to_numpy(dtype=float))
        if not same_nan.all() or np.nanmax(gap) > 1e-3:
            raise SystemExit(f"{t['review_id']}: đặc trưng chấm trực tiếp lệch {other[int(np.nanargmax(gap))]} tới {np.nanmax(gap):.3g}")
        # LSH của bước 3 sót khoảng 13% cặp ở đúng mức 0,5, nên bản chính xác chỉ được phép tìm thấy nhiều hơn
        d_live, d_old = (d[list(DUPLICATES)].to_numpy(dtype=float) for d in (live, old))
        if (np.isnan(d_live) != np.isnan(d_old)).any() or (np.nan_to_num(d_old) > np.nan_to_num(d_live) + 1e-5).any():
            raise SystemExit(f"{t['review_id']}: tra gần trùng sót cặp mà bước 3 đã tìm thấy")
        if np.nan_to_num(np.abs(d_live - d_old)).max() > 1e-5:
            more += 1
        elif abs(s.predict(live)[0] - s.predict(old)[0]) > .02:
            raise SystemExit(f"{t['review_id']}: điểm lệch {abs(s.predict(live)[0] - s.predict(old)[0]):.3g}")
    print(f"chấm lại {CHECKS} review Validation: khớp; {more} review tìm thêm được cặp gần trùng mà LSH bỏ sót")


if __name__ == "__main__":
    r = load_reviews()
    r = r.loc[r["split"].isin(["train", "val"]), ["review_id", "user_id", "product_id", "timestamp", "rating", "text", "split"]].reset_index(drop=True)
    r["text"] = r["text"].fillna("")
    clean = [clean_text(t) for t in r["text"]]
    tmp = DEMO.with_name("demo.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    is_train = (r["split"] == "train").to_numpy()
    ext = TextFeatureExtractor().fit(r[is_train], [c for c, t in zip(clean, is_train) if t])
    rows = np.arange(0, len(r), 100)
    Z = ext.svd_.transform(ext.tfidf_.transform([clean[i] for i in rows]))
    check_refit(pd.DataFrame(Z, columns=[f"txt_svd_{k:03d}" for k in range(Z.shape[1])]).assign(
        review_id=r["review_id"].to_numpy()[rows]), "text")
    joblib.dump({"tfidf": ext.tfidf_, "svd": ext.svd_}, tmp / "text_transform.joblib")
    del ext
    DuplicateIndex.write(tmp, clean)
    write_graph(tmp, r, r["timestamp"].max())
    r[["product_id", "timestamp", "rating"]].to_parquet(tmp / "history.parquet", index=False)

    m = joblib.load(PROJECT_ROOT / "outputs" / "models" / "lightgbm_m2.joblib")
    x = load_features(branches=("behavior", "text"))
    y = load_labels()
    if not (x["review_id"].array == r["review_id"].array).all() or not (y["review_id"].array == r["review_id"].array).all():
        raise SystemExit("review, nhãn và đặc trưng lệch thứ tự")
    booster = m["model"].booster_
    booster.save_model(str(tmp / "model.txt"))              # dạng văn bản của LightGBM, không phụ thuộc phiên bản scikit-learn
    xv = x.loc[~is_train]
    score, label = booster.predict(xv[m["feature_names"]].to_numpy(dtype=np.float32)), y.loc[~is_train, "label"].to_numpy(dtype=int)
    ap = compute_all_metrics(label, score, k_values=[])["average_precision"]
    said = pd.read_csv(PROJECT_ROOT / "results" / "models_comparison.csv").query("algorithm == 'LightGBM' and model == 'M2'")["ap"].iloc[0]
    if abs(ap - said) > 5e-4:
        raise SystemExit(f"AP Validation là {ap:.4f}, kết quả đã công bố là {said:.4f}")
    order = np.argsort(score, kind="stable")
    np.savez(tmp / "validation.npz", score=score[order], label=label[order].astype(np.int8))
    meta = {"features": list(m["feature_names"]), "threshold": float(m["threshold"]), "today": str(r["timestamp"].max().date()), "presets": presets(xv)}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    scorer = LiveScorer(tmp)
    replay(scorer, r, clean, x)
    print("hồ sơ mẫu:", [p["profile"] for p in meta["presets"]], "ngày viết:", meta["today"])
    del scorer                                              # nhả các file .npy đang mở, Windows mới cho đổi tên
    shutil.rmtree(DEMO, ignore_errors=True)
    tmp.rename(DEMO)
    print(f"ghi {DEMO}. Chạy tiếp: python scripts/run_demo.py")
