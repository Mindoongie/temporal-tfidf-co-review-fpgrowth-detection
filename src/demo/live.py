"""Chấm một review vừa viết bằng LightGBM M2 đã chốt, kèm lý do. Không train, không chỉnh mô hình.

    s = LiveScorer(DEMO)                              # thư mục do scripts/make_demo.py tạo
    s.score(text, 5, "3962", {"n": 0})                # tài khoản mới

Đặc trưng lấy từ chính `behavior_features`, `style_features`, `near_duplicate_features` của P1 và P2, trên một bảng nhỏ gồm review của
nhà hàng, lịch sử giả định của người viết và review mới. Mọi dữ liệu đối chiếu chỉ thuộc Train và Validation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.anomaly import temporal_features
from src.behavior import behavior_features
from src.behavior.behavior_features import FEATURES as BEHAVIOR
from src.data.config import PROJECT_ROOT
from src.eval.explain import CONTENT, NAMED, value_kind
from src.graph.features import graph_features
from src.patterns.attributes import review_items
from src.text.near_duplicates import THRESHOLD, near_duplicate_features, shingle_matrix
from src.text.preprocess import clean_text
from src.text.text_features import style_features

DEMO = PROJECT_ROOT / "outputs" / "demo"
RULES = PROJECT_ROOT / "results" / "patterns_rules_filtered.csv"
ALERTS = PROJECT_ROOT / "results" / "graph_recovery_restaurant_alerts.csv"
MAX_CHARS, TOP, NEAR = 5000, 5, 1000         # TOP: số yếu tố hiện ở mỗi nhánh. NEAR: số review Validation có điểm gần nhất dùng để đối chiếu
# Số sao của các review trước đó. "mixed" là một dãy cố định, không lấy ngẫu nhiên để bấm lại vẫn ra cùng kết quả
HABITS = {"mixed": [4, 5, 3, 4, 5, 2, 4], "five": [5], "one": [1]}


class InputError(ValueError):
    """Người dùng nhập sai, hiện nguyên câu lên trang."""


def past_reviews(profile: dict, today: pd.Timestamp) -> pd.DataFrame:
    """Lịch sử giả định: `n` review rải đều từ `first` tới `last` ngày trước hôm nay."""
    try:
        n, first, last = (int(profile.get(k, 0)) for k in ("n", "first", "last"))
        stars = HABITS[profile.get("habit", "mixed")]
    except (TypeError, ValueError, KeyError, OverflowError) as err:
        raise InputError("Hồ sơ người viết không hợp lệ.") from err
    if not 0 <= n <= 500:
        raise InputError("Số review đã viết phải từ 0 đến 500.")
    if n and not 0 <= last <= first <= 3650:
        raise InputError("Review đầu tiên phải trước hoặc cùng ngày review gần nhất, và không quá 3.650 ngày.")
    if n == 1 and first != last:
        raise InputError("Mới viết 1 review thì review đầu tiên cũng là review gần nhất: hai số ngày phải bằng nhau.")
    ago = np.linspace(first, last, n).round().astype(int)
    return pd.DataFrame({"user_id": "writer", "product_id": "elsewhere", "timestamp": today - pd.to_timedelta(ago, unit="D"),
                         "rating": [stars[i % len(stars)] for i in range(n)]})


def behavior_row(context: pd.DataFrame, target: dict) -> pd.DataFrame:
    """Đặc trưng P1 của `target`, trong đó `context` là mọi review khác của nhà hàng và của user."""
    rows = pd.concat([context[["user_id", "product_id", "timestamp", "rating"]].astype({"user_id": object, "product_id": object, "rating": float}),
                      pd.DataFrame([target])], ignore_index=True)
    return behavior_features(rows.assign(review_id=np.arange(len(rows)))).tail(1).drop(columns="review_id").reset_index(drop=True)


class DuplicateIndex:
    """Tra ngược shingle -> review, đọc thẳng từ đĩa nên không tốn RAM. Tính Jaccard chính xác, không qua LSH."""

    def __init__(self, folder: Path):
        load = lambda f: np.load(folder / f"dup_{f}.npy", mmap_mode="r")     # noqa: E731
        self.shingle, self.row, self.size = load("shingle"), load("row"), load("size")

    @staticmethod
    def write(folder: Path, texts_clean: list[str]) -> None:
        S = shingle_matrix(texts_clean)
        size = np.diff(S.indptr).astype(np.int32)
        order = np.argsort(S.indices, kind="stable")
        np.save(folder / "dup_shingle.npy", S.indices[order].astype(np.int32))
        np.save(folder / "dup_row.npy", np.repeat(np.arange(len(size), dtype=np.int32), size)[order])
        np.save(folder / "dup_size.npy", size)

    def find(self, clean: str) -> tuple[np.ndarray, np.ndarray]:
        """Vị trí và độ giống của mọi review có Jaccard từ 0,5, giống nhất đứng đầu."""
        q = shingle_matrix([clean]).indices.astype(np.int32)
        if not len(q):
            return np.empty(0, dtype=int), np.empty(0)
        a, b = np.searchsorted(self.shingle, q, "left"), np.searchsorted(self.shingle, q, "right")
        rows, both = np.unique(np.concatenate([self.row[i:j] for i, j in zip(a, b)]), return_counts=True)
        sim = both / (len(q) + self.size[rows] - both)
        keep = np.flatnonzero(sim >= THRESHOLD)
        keep = keep[np.argsort(-sim[keep], kind="stable")]
        return rows[keep].astype(int), sim[keep]


def text_row(text: str, clean: str, transform: dict, day, found: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng P2. `found` có `timestamp`, `user_id`, `jaccard` của các review giống; người viết là user "writer"."""
    rows = pd.concat([pd.DataFrame({"timestamp": [day], "user_id": ["writer"]}), found[["timestamp", "user_id"]]], ignore_index=True)
    pairs = pd.DataFrame({"i": 0, "j": np.arange(1, len(rows)), "jaccard": found["jaccard"].to_numpy(dtype=float),
                          "same_user": rows["user_id"].iloc[1:].eq("writer").to_numpy(dtype=bool)})
    dup = near_duplicate_features(rows.assign(review_id=np.arange(len(rows))), [clean] + [""] * len(found), pairs)
    Z = transform["svd"].transform(transform["tfidf"].transform([clean])).astype(np.float32)
    return pd.concat([dup.head(1).drop(columns="review_id"), style_features([text], [clean]),
                      pd.DataFrame(Z, columns=[f"txt_svd_{k:03d}" for k in range(Z.shape[1])])], axis=1)


def write_graph(folder: Path, r: pd.DataFrame, today: pd.Timestamp) -> None:
    """P5 của từng nhà hàng trong 30 ngày tới `today`. Mỗi nơi thêm một người viết giả để có dòng kết quả, rồi trừ người đó ra."""
    places = pd.unique(r["product_id"].astype(object))
    probe = pd.DataFrame({"review_id": places, "user_id": [f"probe {p}" for p in places], "product_id": places, "timestamp": today})
    rows = pd.concat([r[["review_id", "user_id", "product_id", "timestamp"]].astype({c: object for c in ("review_id", "user_id", "product_id")}), probe], ignore_index=True)
    g = graph_features(rows).set_index("review_id").loc[places]
    n = g["gra_reviewers_30d"].astype(int)
    fresh = (g["gra_new_reviewer_ratio_30d"] * n).round().astype(int) - 1
    out = {str(p): {"reviewers": int(a) - 1, "fresh": int(b), "shared": int(c)} for p, a, b, c in zip(places, n, fresh, g["gra_max_shared_30d"])}
    (folder / "graph.json").write_text(json.dumps(out), encoding="utf-8")


def _num(v) -> float | None:
    return None if pd.isna(v) else float(v)


class LiveScorer:
    def __init__(self, folder: Path = DEMO):
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.names, self.threshold = self.meta["features"], self.meta["threshold"]
        self.today = pd.Timestamp(self.meta["today"])
        self.booster = lgb.Booster(model_file=str(folder / "model.txt"))
        self.transform, self.duplicates = joblib.load(folder / "text_transform.joblib"), DuplicateIndex(folder)
        self.history = pd.read_parquet(folder / "history.parquet")            # cùng thứ tự dòng với chỉ mục gần trùng
        self.places = {str(p): g for p, g in self.history.groupby("product_id")}
        val = np.load(folder / "validation.npz")
        self.val_score, self.val_label = val["score"], val["label"]           # xếp tăng dần theo điểm
        self.graph = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
        self.rules = pd.read_csv(RULES).sort_values("train_confidence", ascending=False, kind="stable")
        self.alerts = pd.read_csv(ALERTS, dtype={"product_id": str}).groupby("product_id")["snapshot_id"].agg(list).to_dict()
        self.words = {w for w in self.transform["tfidf"].vocabulary_ if " " not in w}

    def options(self) -> dict:
        places = sorted(self.places, key=lambda p: (len(p), p))
        return {"places": [[p, len(self.places[p]), round(float(self.places[p]["rating"].mean()), 2)] for p in places],
                "presets": self.meta["presets"], "today": self.meta["today"], "maxChars": MAX_CHARS}

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster.predict(x[self.names].to_numpy(dtype=np.float32)))

    def _place(self, score: float) -> dict:
        """Vị trí so với Validation, và tỷ lệ bị ẩn thật trong các review có điểm gần nhất."""
        n, k = len(self.val_score), min(NEAR, len(self.val_score))
        below = int(np.searchsorted(self.val_score, score, "left"))
        a = min(max(below - k // 2, 0), n - k)
        return {"above": below / n, "flagged": bool(score >= self.threshold),
                "near": {"n": k, "hidden": float(self.val_label[a:a + k].mean())}}

    def _evidence(self, rows: pd.DataFrame, place: str) -> dict:
        """P3, P4, P5 nhìn thấy gì ở review cuối bảng `rows`. Không nhánh nào trong ba nhánh này được cộng vào điểm của M2."""
        rows = rows.assign(review_id=np.arange(len(rows)))
        items = review_items(rows).iloc[-1]
        have = {c.replace("=", ": ") for c in items.index[items.to_numpy(dtype=bool)]}
        hit = self.rules[[set(r.split(" + ")) <= have for r in self.rules["rule"]]]
        t = temporal_features(rows).iloc[-1]
        return {
            "P3": {"matched": len(hit), "total": len(self.rules), "rules": [
                {"rule": r.rule, "trainRate": r.train_confidence, "rate": _num(r.val_confidence), "lo": _num(r.val_conf_lo), "hi": _num(r.val_conf_hi), "n": int(r.val_n)}
                for r in hit.head(3).itertuples()]},
            "P4": {"week": int(t["tmp_prd_cnt_7d"]), "month": int(t["tmp_prd_cnt_30d"]), "z7": _num(t["tmp_prd_burst_z_7d"]), "z30": _num(t["tmp_prd_burst_z_30d"]),
                   "burst7": bool(t["tmp_prd_is_burst_7d"] == 1), "burst30": bool(t["tmp_prd_is_burst_30d"] == 1), "writer": int(t["tmp_usr_cnt_30d"])},
            "P5": {**self.graph[place], "alerts": self.alerts.get(place, [])}}

    def score(self, text: str, stars: int, place: str, profile: dict) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise InputError("Bạn chưa viết review.")
        if len(text) > MAX_CHARS:
            raise InputError(f"Review dài quá {MAX_CHARS} ký tự.")
        if type(stars) is not int or not 1 <= stars <= 5:
            raise InputError("Số sao phải từ 1 đến 5.")
        if not isinstance(place, str) or place not in self.places:
            raise InputError("Không có nhà hàng này trong dữ liệu.")
        if not isinstance(profile, dict):
            raise InputError("Hồ sơ người viết không hợp lệ.")
        clean = clean_text(text)
        # Đếm trên bài gốc: clean_text bỏ chữ có dấu, "quán" còn lại "qu", "n" và trông như tiếng Anh
        words = [w.lower() for w in re.findall(r"[^\W\d_]+", text)]
        if not any(c.isalpha() for c in clean):
            raise InputError("Review cần có chữ, và nên viết bằng tiếng Anh.")
        at, sim = self.duplicates.find(clean)
        found = self.history.iloc[at].assign(user_id="other", jaccard=sim)
        txt = text_row(text, clean, self.transform, self.today, found)

        # Cùng review, chỉ đổi người viết: hồ sơ đang chọn đứng đầu, rồi tới các hồ sơ mẫu
        shop = self.places[place][["product_id", "timestamp", "rating"]]
        shop = shop.assign(user_id=[f"guest{i}" for i in range(len(shop))])
        target = {"user_id": "writer", "product_id": place, "timestamp": self.today, "rating": float(stars)}
        people = [profile, *(p["profile"] for p in self.meta["presets"])]
        pasts = [past_reviews(p, self.today) for p in people]
        rows = [behavior_row(pd.concat([shop, past]) if len(past) else shop, target).to_numpy() for past in pasts]
        x = pd.concat([pd.DataFrame(np.vstack(rows), columns=list(BEHAVIOR)), pd.concat([txt] * len(people), ignore_index=True)], axis=1)
        points = self.predict(x)
        parts = np.asarray(self.booster.predict(x.loc[:0, self.names].to_numpy(dtype=np.float32), pred_contrib=True))[0]

        svd = np.array([c.startswith("txt_svd_") for c in self.names])
        rows = [{"label": NAMED[c], "kind": value_kind(c), "branch": "P2" if c.startswith("txt_") else "P1",
                 "value": None if pd.isna(x.at[0, c]) else float(x.at[0, c]), "c": float(v)}
                for c, v, s in zip(self.names, parts, svd) if not s]
        rows.append({"label": CONTENT, "kind": "content", "branch": "P2", "value": None, "c": float(parts[:-1][svd].sum())})
        rows.sort(key=lambda r: -abs(r["c"]))
        group = {b: [r for r in rows if r["branch"] == b] for b in ("P1", "P2")}
        everything = pd.concat([d for d in (shop, pasts[0], pd.DataFrame([target])) if len(d)], ignore_index=True)
        everything["text"] = [""] * (len(everything) - 1) + [text]
        known = sum(w in self.words for w in words) / len(words)
        return {**self._place(points[0]),
                "branches": {**{b: {"sum": sum(r["c"] for r in g), "factors": g[:TOP], "rest": sum(r["c"] for r in g[TOP:])} for b, g in group.items()},
                             **self._evidence(everything, place)},
                "people": [{"name": p["name"], **self._place(s)} for p, s in zip(self.meta["presets"], points[1:])],
                "duplicates": [{"sim": float(s), "place": str(r.product_id), "day": str(r.timestamp.date())}
                               for s, r in zip(sim[:3], found.head(3).itertuples())], "nDuplicates": len(sim),
                "notEnglish": known < .6}
