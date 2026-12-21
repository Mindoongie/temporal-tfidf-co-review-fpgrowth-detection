"""Bước 4 của P3: tổ hợp thuộc tính nào dẫn tới "bị lọc"? Nhóm user hay review cùng nhau có bị lọc nhiều hơn không?

    python scripts/analyze_patterns.py                 # cả ba phần, ghi results/patterns_*.csv
    python scripts/analyze_patterns.py rules           # một phần: rules | groups | models (ba phần chạy độc lập)

Luật tìm trên Train, đo lại trên Validation, không đọc nhãn Test. Cần chạy trước:
    python scripts/make_features.py behavior
    python scripts/make_features.py patterns
"""
import argparse

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score, roc_auc_score

from src.behavior.behavior_features import FEATURES as BEH
from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels, load_reviews
from src.data.io import read_table
from src.eval.baseline import predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare
from src.patterns.attributes import review_items
from src.patterns.group_features import FEATURES as FPG
from src.patterns.itemsets import FEATURES as PAT
from src.patterns.itemsets import PatternExtractor, apply_rules, class_rules, rule_score, select_rules
from src.patterns.transactions import TxConfig, build_transactions

OUT = PROJECT_ROOT / "results"
ROOT = INTERIM / "yelpnyc"
# Chốt trước khi xem kết quả: luật phải đúng với ít nhất 250 review bị lọc của Train (0,1%), tối đa 5 điều kiện
MIN_FILTERED, MAX_LEN, MIN_GAIN = 250, 5, 0.01
USER = ([0, 1, 2, 9, np.inf], ["1 review", "2 review", "3-9 review", "từ 10 review"])
ACTIVITY = [2, 4, 9, 19, 49, np.inf]


def save(df: pd.DataFrame, name: str, show: int = 40) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"patterns_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(f"\n== {name} ({len(df)} dòng)\n{df.head(show).round(4).to_string(index=False)}", flush=True)


def rate_ci(y: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Khoảng tin cậy 95% của tỷ lệ bị lọc, lấy mẫu lại theo cụm (user, hoặc cụm user cùng nhóm)."""
    code = pd.factorize(clusters)[0]
    n, k = np.bincount(code), np.bincount(code, weights=y)
    rng, rate = np.random.default_rng(seed), np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(n), len(n))
        rate[b] = k[i].sum() / n[i].sum()
    return tuple(np.percentile(rate, [2.5, 97.5]))


def mined_rules(reviews: pd.DataFrame):
    """Mục của Train/Validation, nhãn, user và các luật "bị lọc" tìm trên Train."""
    seen = reviews[reviews["split"] != "test"].reset_index(drop=True)       # đặc trưng chỉ nhìn quá khứ nên bỏ Test được
    items = review_items(seen)
    d = seen[["review_id", "user_id", "product_id", "split", "timestamp"]].merge(load_labels()[["review_id", "label"]], on="review_id",
                                                      validate="1:1")
    tr = (d["split"] == "train").to_numpy()
    y = d["label"].to_numpy(dtype=int)
    it, iv = items[tr].reset_index(drop=True), items[~tr].reset_index(drop=True)
    every = class_rules(it, y[tr], 1, MIN_FILTERED, MAX_LEN)
    return it, iv, y[tr], y[~tr], d[tr].reset_index(drop=True), d[~tr].reset_index(drop=True), every, select_rules(
        every, it, MIN_GAIN)


def rules() -> None:
    it, iv, yt, yv, dt, dv, every, sel = mined_rules(load_reviews())
    name = lambda s: " + ".join(f"{it.columns[i].replace('=', ': ')}" for i in s)
    print(f"{len(every):,} luật đủ support, {len(sel)} luật sau khi bỏ luật thừa", flush=True)

    def table(r, target):
        v = apply_rules(r, iv, yv, target)
        t = pd.DataFrame({"rule": r["itemset"].map(name), "length": r["length"]})
        for c in ("n", "n_target", "support", "confidence", "lift"):
            t[f"train_{c}"], t[f"val_{c}"] = r[c], v[c]
        return t

    # 1. Luật dẫn tới "bị lọc", khoảng tin cậy trên Validation cho 30 luật đầu
    t = table(sel, 1)
    x = iv.to_numpy(dtype=bool)
    for i, s in enumerate(sel["itemset"].head(30)):
        m = x[:, s].all(axis=1)
        t.loc[i, ["val_conf_lo", "val_conf_hi"]] = rate_ci(yv[m], dv.loc[m, "user_id"].to_numpy())
        t.loc[i, "val_users"] = dv.loc[m, "user_id"].nunique()
    save(t, "rules_filtered", 30)

    # 2. Ghép thêm thuộc tính có làm luật mạnh hơn không? Luật tốt nhất và TB 10 luật tốt nhất theo độ dài
    rows = []
    for k, g in t.groupby("length"):
        top = g.nlargest(10, "train_confidence")
        rows.append({"length": k, "n_rules": len(g), "best_rule": top["rule"].iloc[0],
                     "best_train": top["train_confidence"].iloc[0], "best_val": top["val_confidence"].iloc[0],
                     "top10_train": top["train_confidence"].mean(), "top10_val": top["val_confidence"].mean(),
                     "top10_val_n_target": top["val_n_target"].mean()})
    save(pd.DataFrame(rows), "rules_by_length")

    # 3. Luật tìm trên Train có giữ được trên Validation không?
    up = t[t["train_lift"] > 1]
    save(pd.DataFrame([{
        "min_train_lift": lo, "n_rules": len(g), "spearman_conf": g["train_confidence"].corr(g["val_confidence"], "spearman"),
        "share_val_lift_gt1": (g["val_lift"] > 1).mean(), "median_train_lift": g["train_lift"].median(),
        "median_val_lift": g["val_lift"].median()} for lo in (1, 2, 3) for g in [up[up["train_lift"] >= lo]]]), "rules_stability")

    # Luật yếu đi vì khớp quá mức hay vì dữ liệu trôi theo thời gian? Xem confidence từng năm
    year = pd.concat([dt["timestamp"], dv["timestamp"]], ignore_index=True).dt.year.astype(str)
    x, y, rows = pd.concat([it, iv], ignore_index=True), np.concatenate([yt, yv]), []
    place = pd.concat([dt["product_id"], dv["product_id"]], ignore_index=True)
    in_val = np.arange(len(y)) >= len(yt)
    for cols in ([], ["số sao=1"], ["user có=1 review"], ["số sao=1", "user có=1 review"],
                 ["số sao=1", "user có=1 review", "nhà hàng có=tới 50 review"], ["số sao=5", "user có=1 review"],
                 ["tuổi user=ngày đầu", "độ dài=tới 25 từ"],
                 ["tuổi user=ngày đầu", "độ dài=tới 25 từ", "nhà hàng có=trên 1000 review"]):
        m = x[cols].all(axis=1).to_numpy()
        g = pd.Series(y[m]).groupby(year[m].to_numpy()).agg(["size", "mean"]).loc["2009":]
        p = place[m & in_val].value_counts(normalize=True)
        rows.append({"rule": " + ".join(cols).replace("=", ": ") or "mọi review", "val_restaurants": len(p),
                     "val_largest_restaurant": p.iloc[0]}
                    | {f"rate_{k}": v for k, v in g["mean"].items()} | {f"n_{k}": v for k, v in g["size"].items()})
    save(pd.DataFrame(rows), "rules_by_year")

    # 4. Chiều ngược lại: tổ hợp gần như chắc chắn được hiển thị (phải phủ ít nhất 5% Train)
    shown = select_rules(class_rules(it, yt, 0, int(0.05 * len(it)), 4), it, 0.005)
    save(table(shown, 0), "rules_shown", 15)

    # 5. Tổ hợp phổ biến (không nhãn) mà đặc trưng pat_* dùng, kèm tỷ lệ bị lọc để đọc
    ext = PatternExtractor().fit(pd.DataFrame(), it)
    p = pd.DataFrame({"itemset": [s for s, *_ in ext.patterns_], "length": [len(s) for s, *_ in ext.patterns_],
                      "train_support": [c for _, c, _ in ext.patterns_], "lift_items": [v for *_, v in ext.patterns_]})
    a, b = apply_rules(p, it, yt), apply_rules(p, iv, yv)
    p = p.assign(pattern=p["itemset"].map(name), val_support=b["n"] / len(iv), train_filter_rate=a["confidence"],
                 val_filter_rate=b["confidence"])
    save(p[["pattern", "length", "train_support", "val_support", "lift_items", "train_filter_rate", "val_filter_rate"]],
         "frequent", 15)


def groups() -> None:
    d = load_labels().merge(pd.read_parquet(ROOT / "reviews.parquet", columns=[
        "review_id", "user_id", "product_id", "timestamp"]), on="review_id", validate="1:1")
    d = d.merge(pd.read_parquet(ROOT / "feat_patterns.parquet", columns=["review_id", *FPG]), on="review_id")
    d = d.merge(pd.read_parquet(ROOT / "feat_behavior.parquet", columns=["review_id", "beh_n_reviews"]), on="review_id")
    d["label"] = d["label"].astype(int)
    end = d["timestamp"].max()
    d["total"] = d.groupby("user_id")["review_id"].transform("size")        # tới hết Validation

    # Nhóm còn hiệu lực ở cuối Validation: phiên bản mới nhất của mỗi nhóm tính tới lúc đó
    g = read_table(ROOT, "groups")
    g = g[pd.to_datetime(g["snapshot_id"]) <= end + pd.Timedelta(days=6)]
    g = g.assign(gid=g["group_id"].str.split("@").str[0]).sort_values("snapshot_id").drop_duplicates("gid", keep="last")
    g = g[g["support"] > 0]
    gr = read_table(ROOT, "group_reviews").merge(g[["group_id", "size", "support"]], on="group_id")
    gr = gr.merge(d[["review_id", "user_id", "label"]], on="review_id")
    d["later"] = d["review_id"].isin(gr["review_id"]).astype(int)

    # Thành viên cùng nhóm không độc lập với nhau: gộp mọi user nối với nhau qua nhóm thành một cụm khi lấy mẫu lại
    mem = read_table(ROOT, "group_members").merge(read_table(ROOT, "groups")[["group_id", "snapshot_id"]], on="group_id")
    mem = mem[pd.to_datetime(mem["snapshot_id"]) <= end + pd.Timedelta(days=6)]
    a, b = pd.factorize(mem["user_id"])[0], pd.factorize(mem["group_id"])[0]
    n = a.max() + 1
    comp = connected_components(coo_matrix((np.ones(len(a)), (a, n + b)), shape=(n + b.max() + 1,) * 2), directed=False)[1]
    d["cluster"] = d["user_id"].map(dict(zip(mem["user_id"], comp[a])))
    size = pd.Series(comp[:n]).value_counts()
    print(f"{n:,} user trong {len(size)} cụm, cụm lớn nhất {size.max()} user")

    # 1. Mô tả nhóm
    per = gr.groupby("group_id").agg(size=("size", "first"), support=("support", "first"), reviews=("label", "size"),
                                     filtered=("label", "sum"))
    per["kind"] = np.select([per["filtered"] == 0, per["filtered"] == per["reviews"]], ["hiển thị hết", "bị lọc hết"], "lẫn lộn")
    size = pd.cut(per["size"], [1, 2, 3, np.inf], labels=["2 user", "3 user", "từ 4 user"]).rename("size")
    sup = pd.cut(per["support"], [2, 3, 5, np.inf], labels=["3 lần", "4-5 lần", "từ 6 lần"]).rename("support")
    t = per.groupby([size, sup], observed=True).agg(groups=("reviews", "size"), reviews=("reviews", "sum"),
                                                    filtered=("filtered", "sum")).reset_index()
    save(t.assign(filter_rate=t["filtered"] / t["reviews"]), "groups")
    save(per["kind"].value_counts().rename_axis("labels_in_group").reset_index(name="groups"), "group_labels")

    # 2. Trong và ngoài nhóm. Người trong nhóm viết nhiều hơn hẳn nên phải so với user cùng mức hoạt động
    rows = []
    for how, flag, act in (("chấm ngay cuối tuần", "fpg_has_group", "beh_n_reviews"), ("nhìn lại cuối Validation", "later", "total")):
        for sp in ("train", "val", "cả hai"):
            x = d if sp == "cả hai" else d[d["split"] == sp]
            seg, inside = pd.cut(x[act], [0, 1, *ACTIVITY]), x[flag] == 1
            other = x[~inside].groupby(seg[~inside], observed=True)["label"].mean()
            lo, hi = rate_ci(x.loc[inside, "label"].to_numpy(), x.loc[inside, "cluster"].to_numpy())
            rows.append({"how": how, "split": sp, "coverage": inside.mean(), "n_reviews": inside.sum(),
                         "n_users": x.loc[inside, "user_id"].nunique(), "n_clusters": x.loc[inside, "cluster"].nunique(),
                         "rate_in": x.loc[inside, "label"].mean(),
                         "rate_in_lo": lo, "rate_in_hi": hi, "rate_out": x.loc[~inside, "label"].mean(),
                         "rate_out_same_activity": seg[inside].map(other).astype(float).mean()})
    save(pd.DataFrame(rows), "group_rate")
    rows = []
    for name, x in d.groupby(pd.cut(d["total"], ACTIVITY), observed=True):
        i = x["later"] == 1
        lo, hi = rate_ci(x.loc[i, "label"].to_numpy(), x.loc[i, "cluster"].to_numpy())
        rows.append({"user_total": f"{int(name.left) + 1}-{name.right:g}", "n_in": i.sum(), "users_in": x.loc[i, "user_id"].nunique(),
                     "coverage": i.mean(), "rate_in": x.loc[i, "label"].mean(), "rate_in_lo": lo, "rate_in_hi": hi,
                     "rate_out": x.loc[~i, "label"].mean()})
    save(pd.DataFrame(rows), "group_rate_by_activity")

    # 3. Đổi định nghĩa nhóm thì sao? Chỉ cần biết mỗi review có nằm trong một cặp user đủ support không
    rows = []
    for days in (7, 28, 90):
        for s in (2, 3, 4):
            tx = build_transactions(d, TxConfig(window_days=days, min_support=s, max_tx_size=None))
            m = tx.memberships
            u, users = pd.factorize(m["user_id"])
            M = coo_matrix((np.ones(len(m), np.int32), (u, m["tx_id"])), shape=(len(users), len(tx.transactions))).tocsr()
            P = (M @ M.T).tocsr()
            P.data[P.data < s] = 0
            P.setdiag(0)
            P.eliminate_zeros()
            P.data[:] = 1
            hit = (P @ M).multiply(M).tocoo()           # user u ở giao dịch t cùng ít nhất một bạn đủ support
            keys = pd.MultiIndex.from_arrays([users[hit.row], hit.col])
            rt = tx.review_tx.merge(d[["review_id", "user_id"]], on="review_id")
            ids = rt.loc[pd.MultiIndex.from_frame(rt[["user_id", "tx_id"]]).isin(keys), "review_id"]
            inside, seg = d["review_id"].isin(ids), pd.cut(d["total"], [0, 1, *ACTIVITY] if s > 2 else [0, 1, 2, *ACTIVITY[1:]])
            other = d[~inside].groupby(seg[~inside], observed=True)["label"].mean()
            rows.append({"window_days": days, "min_support": s, "pairs": P.nnz // 2, "coverage": inside.mean(),
                         "rate_in": d.loc[inside, "label"].mean(),
                         "rate_out_same_activity": seg[inside].map(other).astype(float).mean()})
    save(pd.DataFrame(rows), "group_sensitivity")


def models() -> None:
    reviews = load_reviews()
    _, iv, yt, _, _, dv, _, sel = mined_rules(reviews)
    del reviews
    d = load_labels().merge(pd.read_parquet(ROOT / "feat_behavior.parquet"), on="review_id", validate="1:1")
    d = d.merge(pd.read_parquet(ROOT / "feat_patterns.parquet"), on="review_id", validate="1:1")
    d["label"] = d["label"].astype(int)
    tr, va = d[d["split"] == "train"], d[d["split"] == "val"].reset_index(drop=True)
    assert (va["review_id"] == dv["review_id"]).all()
    y, users, beh, pat, fpg = va["label"].to_numpy(), dv["user_id"], list(BEH), list(PAT), list(FPG)

    rows = [{"feature": c, "meaning": (PAT | FPG)[c], "mean_shown": tr.loc[tr["label"] == 0, c].mean(),
             "mean_filtered": tr.loc[tr["label"] == 1, c].mean(), "auc_train": roc_auc_score(tr["label"], tr[c]),
             "auc_val": roc_auc_score(y, va[c])} for c in pat + fpg]
    save(pd.DataFrame(rows), "features")

    sets = {"P1": beh, "P3": pat + fpg, "P1+P3": beh + pat + fpg, "P1+tổ hợp": beh + pat, "P1+nhóm": beh + fpg}
    rule, tables = rule_score(sel, iv, yt.mean()), []
    seg_scores = {"luật mạnh nhất": rule}
    for kind, short in (("logistic_regression", "LR"), ("lightgbm", "LightGBM")):
        s = {k: predict_baseline(train_baseline(tr[c], tr["label"], kind), va) for k, c in sets.items()}
        if short == "LightGBM":
            s["luật mạnh nhất (có nhãn, chỉ để đối chiếu)"] = rule
            seg_scores |= {k: s[k] for k in ("P1", "P3", "P1+P3")}
        t = bootstrap_compare(y, s, groups=users, baseline="P1").assign(algorithm=short)
        tables.append(t.assign(n_features=t["model"].map({k: len(c) for k, c in sets.items()})))
    save(pd.concat(tables).assign(filter_rate=y.mean()), "models")

    rows = []
    for name, i in va.groupby(pd.cut(va["beh_n_reviews"], USER[0], labels=USER[1]), observed=True).groups.items():
        row = {"user": name, "n_reviews": len(i), "filter_rate": y[i].mean()}
        for k, s in seg_scores.items():
            row |= {f"ap_{k}": average_precision_score(y[i], s[i]), f"auc_{k}": roc_auc_score(y[i], s[i])}
        rows.append(row)
    save(pd.DataFrame(rows), "segments")


if __name__ == "__main__":
    parts = {"rules": rules, "groups": groups, "models": models}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", nargs="?", choices=list(parts))
    a = ap.parse_args()
    for k in [a.part] if a.part else parts:
        parts[k]()
