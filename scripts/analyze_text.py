"""Bước 4 của P2: văn bản có thêm gì ngoài hành vi? Review gần trùng có hay bị lọc hơn? Ghi results/text_*.csv.

Train trên Train, chấm trên Validation, không đọc nhãn Test. Cần chạy trước:
    python scripts/make_features.py behavior
    python scripts/make_features.py text
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.behavior.behavior_features import FEATURES as BEH
from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels, load_reviews
from src.eval.baseline import predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare
from src.text.near_duplicates import FEATURES as DUP
from src.text.preprocess import clean_text
from src.text.text_features import STYLE

OUT = PROJECT_ROOT / "results"
USER = ([0, 1, 2, 9, np.inf], ["1 review", "2 review", "3-9 review", "từ 10 review"])
LENGTH = ([0, 25, 50, 100, 200, np.inf], ["1-25 từ", "26-50 từ", "51-100 từ", "101-200 từ", "trên 200 từ"])


def save(df: pd.DataFrame, name: str, show: bool = True) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"text_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    if show:
        print(f"\n== {name}\n{df.round(4).to_string(index=False)}", flush=True)


def models(d: pd.DataFrame, txt: list[str]) -> pd.DataFrame:
    """Chấm mọi mô hình trên Validation, trả về bảng Validation kèm cột điểm."""
    d = d.assign(too_short=d["txt_dup_max_sim"].isna().astype(float), **{f"{c}_filled": d[c].fillna(0) for c in DUP})
    tr, va = d[d["split"] == "train"], d[d["split"] == "val"].reset_index(drop=True)
    y, beh = va["label"].to_numpy(), list(BEH)
    content = [c for c in txt if c not in STYLE and c not in DUP]
    sets = {"P1": beh, "P2": txt, "P1+P2": beh + txt}
    parts = {"P2 chỉ phong cách": list(STYLE), "P2 chỉ gần trùng": list(DUP), "P2 chỉ nội dung": content,
             "P1+phong cách": beh + list(STYLE), "P1+gần trùng": beh + list(DUP), "P1+nội dung": beh + content,
             # cột gần trùng có NaN = "quá ngắn để so": tách xem mô hình học từ bản sao hay từ cờ đó
             "P1+gần trùng, bỏ cờ quá ngắn": beh + [f"{c}_filled" for c in DUP],
             "P1+chỉ cờ quá ngắn": beh + ["too_short"]}
    tables = []
    for kind, short, use in (("logistic_regression", "LR", sets), ("lightgbm", "LightGBM", sets | parts)):
        s = {k: predict_baseline(train_baseline(tr[c], tr["label"], kind), va) for k, c in use.items()}
        tables.append(bootstrap_compare(y, s, groups=va["user_id"], baseline="P1").assign(
            algorithm=short, n_features=[len(c) for c in use.values()]))
        for k in sets:
            va[f"{short} {k}"] = s[k]
    save(pd.concat(tables).assign(filter_rate=y.mean()), "models")
    return va


def near_duplicates(d: pd.DataFrame) -> None:
    sim = pd.cut(d["txt_dup_max_sim"], [-1, 0, 0.7, 0.9, 0.9999, 1.01],
                 labels=["dưới 0,5", "0,5-0,7", "0,7-0,9", "0,9-1", "trùng hẳn"]).astype(object)
    sim = sim.where(d["txt_dup_max_sim"].notna(), "quá ngắn để so")
    g = d.groupby(["split", sim.rename("max_sim")])["label"].agg(["size", "mean"]).reset_index()
    save(g, "duplicate_rate")

    # Tách hai chiều dễ gây nhiễu: user mới hay cũ, và bản sao của chính mình hay của người khác
    who = np.select([d["txt_dup_max_sim_other_user"] >= 0.5, d["txt_dup_max_sim_same_user"] >= 0.5],
                    ["giống review của user khác", "chỉ giống review của chính mình"], "không gần trùng")
    seg = pd.cut(d["beh_n_reviews"], USER[0], labels=USER[1])
    g = d.groupby([seg.rename("user"), pd.Series(who, index=d.index, name="kind")], observed=True)["label"]
    save(g.agg(["size", "sum", "mean"]).reset_index(), "duplicate_by_user")

    # Review ngắn vừa dễ trùng ngẫu nhiên vừa hay bị lọc, nên so trong từng khoảng độ dài
    other = np.where(d["txt_dup_max_sim_other_user"] >= 0.5, "giống review của user khác", "còn lại")
    ok = d["txt_dup_max_sim"].notna()
    length = pd.cut(d["txt_n_words"], [0, 10, 25, 50, np.inf], labels=["tới 10 từ", "11-25 từ", "26-50 từ", "trên 50 từ"])
    g = d[ok].groupby([length[ok].rename("length"), pd.Series(other, index=d.index, name="kind")[ok]], observed=True)
    save(g["label"].agg(["size", "sum", "mean"]).reset_index(), "duplicate_by_length")

    # Cụm = thành phần liên thông của các cặp gần trùng trong Train + Validation
    p = pd.read_parquet(PROJECT_ROOT / "outputs" / "near_duplicate_pairs_yelpnyc.parquet")
    pos = pd.Series(np.arange(len(d)), index=d["review_id"].to_numpy())
    p = p[p["review_id_1"].isin(pos.index) & p["review_id_2"].isin(pos.index)]
    a, b = pos.loc[p["review_id_1"]].to_numpy(), pos.loc[p["review_id_2"]].to_numpy()
    comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(d),) * 2), directed=False)[1]
    c = d.assign(cluster=comp).groupby("cluster").agg(
        size=("label", "size"), filtered=("label", "sum"), users=("user_id", "nunique"),
        restaurants=("product_id", "nunique"), first=("timestamp", "min"), last=("timestamp", "max"),
        example=("text", "first"))
    c = c[c["size"] >= 2]
    kind = np.where(c["users"] > 1, "nhiều user", "một user")
    size = pd.cut(c["size"], [1, 2, 5, np.inf], labels=["2 review", "3-5 review", "từ 6 review"])
    g = c.groupby([kind, size], observed=True).agg(clusters=("size", "size"), reviews=("size", "sum"),
                                                   filtered=("filtered", "sum")).reset_index(names=["users", "cluster"])
    save(g.assign(filter_rate=g["filtered"] / g["reviews"]), "clusters")
    # Câu review gốc chỉ in ra màn hình để đọc, không lưu vào results/
    for r in c.sort_values("size", ascending=False).head(12).itertuples():
        print(f"{r.size} review, {r.filtered} bị lọc, {r.users} user, {r.restaurants} nhà hàng, "
              f"{r.first:%m/%Y}-{r.last:%m/%Y}: {r.example[:110]!r}")


def errors(va: pd.DataFrame) -> None:
    """P1+P2 hơn P1 ở đâu, và mô hình sai kiểu gì."""
    rows, y = [], va["label"]
    for by, col, (bins, names) in (("số review của user", "beh_n_reviews", USER), ("độ dài", "txt_n_words", LENGTH)):
        for name, g in va.groupby(pd.cut(va[col], bins, labels=names), observed=True):
            row = {"by": by, "group": name, "n_reviews": len(g), "filter_rate": g["label"].mean()}
            for k in ("P1", "P2", "P1+P2"):
                row |= {f"ap_{k}": average_precision_score(g["label"], g[f"LightGBM {k}"]),
                        f"auc_{k}": roc_auc_score(g["label"], g[f"LightGBM {k}"])}
            rows.append(row)
    save(pd.DataFrame(rows), "segments")

    s = va["LightGBM P1+P2"]
    top, low = s.rank(ascending=False, method="first") <= y.sum(), s <= s.median()
    kinds = {"bị lọc, mô hình bắt được": top & (y == 1), "bị lọc, mô hình bỏ sót hẳn": low & (y == 1),
             "hiển thị, mô hình báo nhầm": top & (y == 0), "hiển thị, mô hình đúng": low & (y == 0)}
    cols = ["beh_n_reviews", "beh_days_since_first", "raw_rating", "txt_n_words", "txt_n_exclaim",
            "txt_first_singular_ratio", "prd_n_reviews"]
    t = pd.DataFrame([{"kind": k, "n_reviews": int(m.sum()), "single_review_user": (va.loc[m, "beh_n_reviews"] == 1).mean()}
                      | va.loc[m, cols].mean().to_dict() for k, m in kinds.items()])
    save(t, "errors")
    for k in ("bị lọc, mô hình bỏ sót hẳn", "hiển thị, mô hình báo nhầm"):
        print(f"\n-- {k}")
        for x in va[kinds[k]].sample(4, random_state=0).itertuples():
            print(f"[{int(x.raw_rating)} sao, user có {int(x.beh_n_reviews)} review] {x.text[:200]!r}")


def words(d: pd.DataFrame) -> None:
    """Từ nào gắn với "bị lọc"? Hệ số LR trên TF-IDF, từng loại phong cách so riêng từng cột."""
    tr, va = d[d["split"] == "train"], d[d["split"] == "val"]
    rows = []
    for c in list(STYLE) + list(DUP):
        rows.append({"feature": c, "meaning": (STYLE | DUP)[c],
                     "mean_shown": tr.loc[tr["label"] == 0, c].mean(), "mean_filtered": tr.loc[tr["label"] == 1, c].mean(),
                     "auc_train": roc_auc_score(tr["label"], tr[c].fillna(0)),
                     "auc_val": roc_auc_score(va["label"], va[c].fillna(0))})
    save(pd.DataFrame(rows), "style")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=200, max_df=0.95, sublinear_tf=True, lowercase=False,
                          token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    X = vec.fit_transform([clean_text(t) for t in tr["text"]])
    coef = pd.Series(LogisticRegression(C=0.03, max_iter=300, class_weight="balanced").fit(X, tr["label"]).coef_[0],
                     index=vec.get_feature_names_out()).sort_values()
    save(pd.concat([pd.DataFrame({"side": "bị lọc", "term": coef.index[::-1][:30], "coef": coef.values[::-1][:30]}),
                    pd.DataFrame({"side": "hiển thị", "term": coef.index[:30], "coef": coef.values[:30]})]), "terms")


def main() -> None:
    root = INTERIM / "yelpnyc"
    txt = pd.read_parquet(root / "feat_text.parquet")
    d = load_labels().merge(pd.read_parquet(root / "feat_behavior.parquet"), on="review_id", validate="1:1")
    d = d.merge(txt, on="review_id", validate="1:1")
    d = d.merge(load_reviews()[["review_id", "user_id", "product_id", "timestamp", "text"]], on="review_id")
    d["label"] = d["label"].astype(int)
    cols = [c for c in txt if c != "review_id"]
    del txt
    near_duplicates(d)
    words(d)
    va = models(d, cols)
    errors(va)


if __name__ == "__main__":
    main()
