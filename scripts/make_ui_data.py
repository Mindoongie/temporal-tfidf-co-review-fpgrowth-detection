"""Dựng gói dữ liệu cho các trang tra cứu của giao diện, ghi vào outputs/ui/ (không commit). Đặc tả: docs/ui.md, mục 3.

    python scripts/make_ui_data.py

Chỉ có Train và Validation, không train lại, không đọc nhãn Test. Kiểm tra xong hết mới ghi; sai một điều kiện là dừng, gói cũ giữ nguyên.
Cần có sẵn: feat_behavior, feat_text, feat_anomaly, near_duplicate_pairs_yelpnyc.parquet và outputs/models/lightgbm_m2.joblib.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import base64
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.behavior.behavior_features import FEATURES as BEHAVIOR
from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_features, load_labels, load_reviews
from src.eval.baseline import predict_baseline
from src.eval.graph_recovery import weekly_alerts
from src.eval.metrics import compute_all_metrics
from src.patterns.attributes import BINS, review_items
from src.patterns.itemsets import count, pack
from src.text.near_duplicates import FEATURES as DUPLICATES
from src.text.near_duplicates import THRESHOLD
from src.text.text_features import STYLE

OUT = PROJECT_ROOT / "outputs" / "ui"
RESULTS = PROJECT_ROOT / "results"
FORMAT = 1                                  # tăng khi đổi cấu trúc file, cùng với FORMAT trong frontend/web/pages/bundle.js
EXCERPT, TOP, USER_FILES = 12, 8, 128       # số từ của trích đoạn, số yếu tố hiện cho mỗi review, số file lịch sử user
TOLERANCE = 5e-4
# Mô tả gốc của cột gần trùng viết tắt "như trên", đứng một mình thì không đọc được
NAMED = {**BEHAVIOR, **STYLE, **DUPLICATES, "txt_dup_max_sim": "Độ giống cao nhất với một review đã có",
         "txt_dup_max_sim_same_user": "Độ giống cao nhất với review khác của chính user",
         "txt_dup_max_sim_other_user": "Độ giống cao nhất với review của user khác"}
CONTENT = "Nội dung bài viết (100 chiều SVD của TF-IDF)"
BURST = {"tmp_prd_burst_z_7d": "z7", "tmp_prd_burst_z_30d": "z30", "tmp_prd_is_burst_7d": "burst7", "tmp_prd_is_burst_30d": "burst30"}


# ---------------------------------------------------------------- dựng bảng
def build(name: str = "yelpnyc", root: Path = INTERIM, pairs: Path | None = None, model: Path | None = None) -> dict:
    """Mọi bảng của gói, chưa ghi gì. Bảng nào cũng chỉ có Train và Validation."""
    outputs = PROJECT_ROOT / "outputs"
    pairs, model = pairs or outputs / f"near_duplicate_pairs_{name}.parquet", joblib.load(model or outputs / "models" / "lightgbm_m2.joblib")
    everything = load_reviews(name, root)
    test_ids = set(everything.loc[everything["split"] == "test", "review_id"])
    r = everything[everything["split"].isin(["train", "val"])].reset_index(drop=True)
    del everything                                      # các bảng này lớn, máy ít RAM phải swap nếu giữ tới cuối
    x = load_features(name, ("behavior", "text", "anomaly"), root=root)
    y = load_labels(name, root=root)
    if not (r["review_id"].array == y["review_id"].array).all() or not (r["review_id"].array == x["review_id"].array).all():
        raise ValueError("review, nhãn và đặc trưng lệch thứ tự")
    sunday = r["timestamp"] + pd.to_timedelta(6 - r["timestamp"].dt.dayofweek, unit="D")
    if (sunday.dt.strftime("%Y-%m-%d") != r["snapshot_id"]).any():
        raise ValueError("snapshot_id không phải Chủ nhật cuối tuần của review")

    # Mã user xáo ngẫu nhiên, không đặt seed: thứ tự user_id có thông tin về nhãn, và không ai được dò ngược lại
    rng = np.random.default_rng()
    code, users = pd.factorize(r["user_id"])
    r["user_key"] = rng.permutation(len(users))[code]
    r["label"] = y["label"].astype(int)
    r["beh_n_reviews"], r["txt_n_words"] = x["beh_n_reviews"].astype(int), x["txt_n_words"].astype(int)
    r["text"] = r["text"].fillna("").map(lambda t: " ".join(t.split()))      # Yelp lưu dấu cách kép thành '\xa0 '
    r["week"] = sunday
    r = pd.concat([r, x[list(BURST)].rename(columns=BURST)], axis=1)

    # Chấm Validation bằng mô hình đã lưu. Hạng = số review có điểm từ mức này trở lên, nên review bằng điểm có cùng hạng
    val = (r["split"] == "val").to_numpy()
    xv = x.loc[val, model["feature_names"]]
    del x
    score = predict_baseline(model, xv)
    parts = np.asarray(model["model"].booster_.predict(xv, pred_contrib=True))
    margin = np.asarray(model["model"].booster_.predict(xv, raw_score=True))
    names = model["feature_names"]
    svd = [i for i, c in enumerate(names) if c.startswith("txt_svd_")]
    named = [i for i, c in enumerate(names) if c not in {names[j] for j in svd}]
    unknown = [names[i] for i in named if names[i] not in NAMED]
    if unknown:
        raise ValueError(f"cột của mô hình chưa có mô tả: {unknown[:5]}")
    contrib = pd.DataFrame(parts[:, named], columns=[names[i] for i in named])
    contrib["content"], contrib["base"] = parts[:, svd].sum(axis=1), parts[:, -1]
    contrib.insert(0, "review_id", r.loc[val, "review_id"].to_numpy())
    r.loc[val, "score"] = score
    r.loc[val, "rank"] = pd.Series(score, index=r.index[val]).rank(method="max", ascending=False)
    r["flagged"] = r["score"] >= model["threshold"]

    alerts, edges = _alerts(r)
    train = r[~val].reset_index(drop=True)
    items = review_items(train[["review_id", "user_id", "product_id", "timestamp", "rating", "text"]])
    items.insert(0, "review_id", train["review_id"])
    items["user_key"], items["label"] = train["user_key"], train["label"]
    del train

    p = pd.read_parquet(pairs)[["review_id_1", "review_id_2", "jaccard", "same_user"]]
    seen = set(r["review_id"])
    p = p[p["review_id_1"].isin(seen) & p["review_id_2"].isin(seen)].reset_index(drop=True)

    # Cùng ngày thì xếp ngẫu nhiên: thứ tự trong file nguồn luôn để review bị ẩn lên trước
    r = r.assign(shuffle=rng.random(len(r))).sort_values(["product_id", "timestamp", "shuffle"], ignore_index=True)
    weeks = r.groupby(["product_id", "week"], as_index=False).agg(
        n=("label", "size"), hidden=("label", "sum"), stars=("rating", "mean"), **{c: (c, "first") for c in BURST.values()})
    return {
        "test_ids": test_ids, "margin": margin,
        "values": xv[[names[i] for i in named]].reset_index(drop=True),
        "tables": {
            "reviews": r[["review_id", "user_key", "product_id", "timestamp", "split", "rating", "label", "beh_n_reviews",
                          "txt_n_words", "score", "rank", "flagged"]],
            "texts": r[["review_id", "product_id", "text"]], "contrib": contrib, "items": items, "product_week": weeks,
            "pairs": p, "alerts": alerts, "alert_edges": edges},
    }


def _alerts(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cảnh báo P5 trên dữ liệu gốc: cùng code và tham số với results/graph_recovery_restaurant_alerts.csv."""
    at, alerts, edges = r.set_index("review_id"), [], []
    rows = r[["review_id", "user_id", "product_id", "timestamp", "rating", "split"]].astype({"user_id": object, "product_id": object})     # so chuỗi kiểu object nhanh gấp bốn
    for a in weekly_alerts(rows, None, compare=False):
        if a["method"] != "directional_dense":
            continue
        alerts.append({"alert_id": len(alerts), "snapshot_id": a["mined_through"], "size": len(a["user_ids"]), "n_products": a["support"],
                       "density": a["density"], "recurring": a["recurring"], "products": ",".join(a["product_ids"])})
        e = at.loc[a["window_review_ids"], ["user_key", "product_id", "rating", "timestamp", "label", "beh_n_reviews"]]
        edges.append(e.reset_index().assign(alert_id=alerts[-1]["alert_id"]))
    columns = ["alert_id", "snapshot_id", "size", "n_products", "density", "recurring", "products"]
    return pd.DataFrame(alerts, columns=columns), pd.concat(edges, ignore_index=True) if edges else pd.DataFrame()


# ---------------------------------------------------------------- kiểm tra
def reported() -> dict:
    """Số đã công bố trong results/ mà gói phải tái tạo đúng."""
    m2 = lambda f: pd.read_csv(RESULTS / f"{f}.csv").query("algorithm == 'LightGBM' and model == 'M2'").iloc[0]     # noqa: E731
    ap, point = m2("models_comparison"), m2("models_operating_point")
    return {"ap": ap["ap"], "precision": point["precision_at_best_threshold"], "recall": point["recall_at_best_threshold"],
            "alerts": pd.read_csv(RESULTS / "graph_recovery_restaurant_alerts.csv", dtype={"product_id": str}),
            "rules": pd.read_csv(RESULTS / "patterns_rules_filtered.csv")}


def check(b: dict, expected: dict) -> dict:
    """Báo lỗi nếu lộ Test, lộ user hoặc số không khớp `expected`. Trả về các thước đo tính lại để ghi vào manifest."""
    t = b["tables"]
    for name, d in t.items():
        if "user_id" in d:
            raise ValueError(f"{name}: còn cột user_id")
        for c in (c for c in d if "review_id" in c):
            if d[c].isin(b["test_ids"]).any():
                raise ValueError(f"{name}.{c}: còn review thuộc Test")
    if not t["reviews"]["split"].isin(["train", "val"]).all():
        raise ValueError("reviews: có tập khác Train và Validation")

    v = t["reviews"][t["reviews"]["split"] == "val"]
    y, flagged = v["label"].to_numpy(), v["flagged"].to_numpy()
    found = {"ap": compute_all_metrics(y, v["score"], k_values=[])["average_precision"],
             "precision": float(y[flagged].mean()), "recall": float(flagged[y == 1].mean())}
    for k, got in found.items():
        if not abs(got - expected[k]) <= TOLERANCE:
            raise ValueError(f"{k} trên Validation là {got:.4f}, kết quả đã công bố là {expected[k]:.4f}")

    places = t["alerts"].assign(product_id=t["alerts"]["products"].str.split(",")).explode("product_id")
    key = ["snapshot_id", "product_id", "size", "n_products", "recurring"]
    mine, want = (d.astype({"product_id": str, "recurring": bool}).sort_values(key, ignore_index=True) for d in (places, expected["alerts"]))
    n_alerts = len(expected["alerts"].drop_duplicates(["snapshot_id", "size", "n_products", "density"]))
    if len(t["alerts"]) != n_alerts or mine[key].to_numpy().tolist() != want[key].to_numpy().tolist() \
            or not np.allclose(mine["density"].astype(float), want["density"].astype(float)):
        raise ValueError(f"cảnh báo P5 ({len(t['alerts'])}) khác danh sách đã công bố ({n_alerts})")

    gap = np.abs(t["contrib"].drop(columns="review_id").sum(axis=1).to_numpy() - b["margin"]).max()
    if not gap <= 1e-6:
        raise ValueError(f"tổng đóng góp lệch điểm thô của mô hình tới {gap:.2g}")

    items = t["items"].drop(columns=["review_id", "user_key", "label"])
    bits, hidden = pack(items), pack(items[t["items"]["label"].to_numpy() == 1])
    where = {c.replace("=", ": "): i for i, c in enumerate(items.columns)}
    for rule in expected["rules"].itertuples():
        s = [where[c] for c in rule.rule.split(" + ")]
        if (count(bits, s), count(hidden, s)) != (rule.train_n, rule.train_n_target):
            raise ValueError(f"luật '{rule.rule}' đếm trên Train khác results/patterns_rules_filtered.csv")
    return found


# ---------------------------------------------------------------- ghi file
def _days(s: pd.Series) -> list[int]:
    """Số ngày từ 1/1/1970."""
    return pd.to_datetime(s).to_numpy().astype("datetime64[D]").astype(int).tolist()


def _excerpt(text: str) -> str:
    words = text.split()
    return text if len(words) <= EXCERPT else re.sub(r"[.,;:!?]+$", "", " ".join(words[:EXCERPT])) + "…"


def _num(v, digits: int = 4):
    """Số gọn cho JSON; ô trống thành null."""
    return None if pd.isna(v) else int(v) if float(v).is_integer() else float(f"{v:.{digits}g}")


def _packed_items(t: pd.DataFrame) -> dict:
    """Mỗi review Train thành một số nguyên: bit 0 là nhãn, rồi tới 11 thuộc tính. Xếp theo user để lấy mẫu theo user."""
    t = t.sort_values("user_key", kind="stable")
    code, shift, attrs = t["label"].to_numpy(dtype=np.uint32), 1, []
    for name in BINS:
        cols = [c for c in t if c.startswith(name + "=")]
        k, width = t[cols].to_numpy(dtype=bool).argmax(axis=1).astype(np.uint32), len(cols).bit_length()
        code |= k << np.uint32(shift)
        attrs.append({"name": name, "values": [c.split("=", 1)[1] for c in cols], "shift": shift, "mask": 2 ** width - 1})
        shift += width
    assert shift <= 32
    b64 = lambda a, kind: base64.b64encode(a.astype(kind).tobytes()).decode()          # noqa: E731
    return {"attrs": attrs, "codes": b64(code, "<u4"), "perUser": b64(t.groupby("user_key").size().to_numpy(), "<u2")}


def _kind(col: str) -> str:
    """Cách in giá trị: có/không, phần trăm, thứ trong tuần, số."""
    return "flag" if "_is_" in col else "weekday" if "day_of_week" in col else "percent" if re.search("ratio|pct|max_sim", col) else "number"


def write(b: dict, metrics: dict, out: Path = OUT) -> Path:
    """Ghi ra thư mục tạm rồi mới đổi tên, nên không bao giờ có gói nửa cũ nửa mới."""
    t, tmp = b["tables"], out.with_name(out.name + ".tmp")
    if out.exists() and not (out / "manifest.js").exists():
        raise ValueError(f"{out} không phải gói dữ liệu của giao diện, không ghi đè")
    shutil.rmtree(tmp, ignore_errors=True)
    for d in ("r", "t", "u"):
        (tmp / d).mkdir(parents=True)

    def save(name: str, value) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (tmp / f"{name}.js").write_text(f"UI[{json.dumps(name)}]={body};\n", encoding="utf-8", newline="\n")

    r = t["reviews"].assign(day=_days(t["reviews"]["timestamp"]), text=t["texts"]["text"], val=t["reviews"]["split"].eq("val").astype(int))
    r["excerpt"] = r["text"].map(_excerpt)
    if not r["product_id"].str.fullmatch(r"[\w-]+").all():
        raise ValueError("mã nhà hàng không dùng làm tên file được")

    # Tám yếu tố lớn nhất của từng review Validation, phần còn lại cộng gộp
    cols = [c for c in t["contrib"] if c not in ("review_id", "base")]
    c, values = t["contrib"][cols].to_numpy(), b["values"].reindex(columns=cols).to_numpy(dtype=float)
    top = np.argsort(-np.abs(c), axis=1, kind="stable")[:, :TOP]
    why = {rid: [_num(c[i].sum() - c[i, top[i]].sum(), 3), [[int(j), _num(c[i, j], 3), _num(values[i, j])] for j in top[i]]]
           for i, rid in enumerate(t["contrib"]["review_id"])}

    weeks = {p: g for p, g in t["product_week"].groupby("product_id")}
    for p, g in r.groupby("product_id"):
        w = weeks[p]
        save(f"r/{p}", {
            "id": g["review_id"].tolist(), "day": g["day"].tolist(), "val": g["val"].tolist(), "stars": g["rating"].astype(int).tolist(),
            "hidden": g["label"].tolist(), "user": g["user_key"].tolist(), "n": g["beh_n_reviews"].tolist(),
            "rank": [_num(v) if pd.isna(v) else int(v) for v in g["rank"]], "why": [why.get(i) for i in g["review_id"]],
            "weeks": {"day": _days(w["week"]), "n": w["n"].tolist(), "hidden": w["hidden"].tolist(), "stars": [_num(v, 3) for v in w["stars"]],
                      "z7": [_num(v, 3) for v in w["z7"]], "z30": [_num(v, 3) for v in w["z30"]],
                      "burst": ((w["burst7"] == 1) | (w["burst30"] == 1)).astype(int).tolist()}})
        save(f"t/{p}", g["text"].tolist())

    # Danh sách Validation, xếp theo hạng. Nhà hàng ghi bằng vị trí trong manifest.places
    places = r.groupby("product_id").agg(n=("label", "size"), hidden=("label", "sum"), n_val=("val", "sum"))
    places = places.loc[sorted(places.index, key=lambda p: (len(p), p))]
    where = {p: i for i, p in enumerate(places.index)}
    v = r[r["val"] == 1].sort_values("rank", kind="stable")
    save("index", {"id": v["review_id"].tolist(), "place": v["product_id"].map(where).tolist(), "day": v["day"].tolist(),
                   "stars": v["rating"].astype(int).tolist(), "n": v["beh_n_reviews"].tolist(), "hidden": v["label"].tolist(),
                   "rank": v["rank"].astype(int).tolist(), "excerpt": v["excerpt"].tolist()})

    # Lịch sử của user có từ 2 review, chỉ kèm trích đoạn
    many = r[r.duplicated("user_key", keep=False)].sort_values("day", kind="stable")
    entry = ["review_id", "product_id", "day", "rating", "label", "val", "excerpt"]
    files: list[dict] = [{} for _ in range(USER_FILES)]
    for k, row in zip(many["user_key"].tolist(), many.astype({"rating": int})[entry].astype(object).to_numpy().tolist()):
        files[k % USER_FILES].setdefault(k, []).append(row)
    for f, users in enumerate(files):
        save(f"u/{f}", users)

    at = r.set_index("review_id")
    ends = pd.unique(t["pairs"][["review_id_1", "review_id_2"]].to_numpy().ravel())
    save("pairs", {"pairs": [[a, z, _num(s, 3), int(u)] for a, z, s, u in t["pairs"].itertuples(index=False)],
                   "reviews": {i: dict(zip(("place", "day", "stars", "hidden", "val", "words", "text"), row)) for i, row in zip(
                       ends, at.loc[ends, ["product_id", "day", "rating", "label", "val", "txt_n_words", "text"]].astype(
                           {"rating": int}).astype(object).to_numpy().tolist())}})

    e = t["alert_edges"]
    save("alerts", [{"week": a.snapshot_id, "size": int(a.size), "density": _num(a.density), "recurring": bool(a.recurring), "places": a.products.split(","),
                     "edges": [[int(k), p, int(s), d, int(y), int(n)] for k, p, s, d, y, n in zip(
                         g["user_key"], g["product_id"], g["rating"], _days(g["timestamp"]), g["label"], g["beh_n_reviews"])]}
                    for a in t["alerts"].set_index("alert_id", drop=False).itertuples(index=False)
                    for g in [e[e["alert_id"] == a.alert_id].sort_values(["timestamp", "user_key"])]])
    save("items", _packed_items(t["items"]))

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"format": FORMAT, "commit": commit, "created": datetime.now().isoformat(timespec="minutes"),
                "rows": {k: len(d) for k, d in t.items()}, **{k: round(x, 4) for k, x in metrics.items()},
                "nVal": len(v), "nFlagged": int(v["flagged"].sum()), "minSimilarity": THRESHOLD,
                "factors": [[CONTENT, "content"] if x == "content" else [NAMED[x], _kind(x)] for x in cols],
                "places": [[p, *map(int, row)] for p, row in zip(places.index, places.to_numpy())]}
    save("manifest", manifest)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


if __name__ == "__main__":
    bundle = build()
    try:
        done = check(bundle, reported())
    except ValueError as err:
        raise SystemExit(f"Không ghi gói dữ liệu: {err}")
    path = write(bundle, done)
    size = sum(f.stat().st_size for f in path.rglob("*.js")) / 1e6
    print(f"ghi {path}: {size:.0f} MB, " + ", ".join(f"{k} {len(d):,}" for k, d in bundle["tables"].items()))
    print("Validation: " + ", ".join(f"{k} {v:.4f}" for k, v in done.items()))
