"""Bảng split dùng chung, bộ phát triển và cửa vào dữ liệu."""
import pandas as pd
import pytest

from src.data.dataset import load_features, load_labels, load_reviews, save_features
from src.data.io import read_table, write_table
from src.data.mock import make_mock
from src.data.schema import FEATURE_PREFIXES, SPLIT, SchemaError, validate
from src.data.slices import write_slice
from src.data.snapshot import LABEL_COLS, LeakageError
from src.data.temporal_split import make_split_table, sample_dev_products


@pytest.fixture(scope="module")
def reviews():
    return make_mock(n_users=600, n_products=30, n_reviews=2500, n_groups=3, seed=7)["reviews"]


@pytest.fixture(scope="module")
def split(reviews):
    return make_split_table(reviews.drop(columns=LABEL_COLS))


@pytest.fixture(scope="module")
def root(reviews, split, tmp_path_factory):
    root = tmp_path_factory.mktemp("interim")
    write_table(split, write_slice(reviews, root, "mini"), "split")
    return root


def test_split_covers_reviews_once_in_time_order(reviews, split):
    assert validate(split, SPLIT) == []
    assert set(split["review_id"]) == set(reviews["review_id"])
    t = reviews.merge(split, on="review_id").groupby("split")["timestamp"].agg(["min", "max", "size"])
    assert t.loc["train", "max"] < t.loc["val", "min"] and t.loc["val", "max"] < t.loc["test", "min"]
    assert (t["size"] / len(reviews)).round(2).between(0.10, 0.75).all()


def test_no_week_is_shared_and_ids_match_snapshots(reviews, split, root):
    assert (split.groupby("snapshot_id")["split"].nunique() == 1).all()
    snaps = read_table(root / "mini", "snapshots")
    m = reviews.merge(split, on="review_id").merge(snaps, on="snapshot_id", how="left")
    assert (m["timestamp"] <= m["cutoff"]).all()
    assert (m["prev_cutoff"].isna() | (m["timestamp"] > m["prev_cutoff"])).all()


def test_split_does_not_depend_on_row_order(reviews, split):
    again = make_split_table(reviews.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(again, split)


def test_dev_sample_ignores_products_only_in_test(reviews, split):
    r = reviews.copy()
    test_ids = split.loc[split["split"] == "test", "review_id"]
    r.loc[r["review_id"] == test_ids.iloc[-1], "product_id"] = "only_in_test"
    pool = r["product_id"].nunique() - 1
    picked = sample_dev_products(r, split, pool, seed=1)
    assert len(set(picked)) == pool and "only_in_test" not in picked
    assert sample_dev_products(r, split, 5, seed=1) == sample_dev_products(r, split, 5, seed=1)


def test_load_reviews_projects_out_labels(root, monkeypatch):
    read = pd.read_parquet

    def check_columns(path, **kwargs):
        if path.name == "reviews.parquet":
            assert not set(kwargs["columns"]).intersection(LABEL_COLS)
        return read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", check_columns)
    load_reviews("mini", root)


def test_load_labels_filters_before_reading(root, split, monkeypatch):
    read = pd.read_parquet
    allowed = set(split.loc[split.split == "train", "review_id"])
    requests = []

    def check_filter(path, **kwargs):
        if path.name == "reviews.parquet" and kwargs.get("columns") != ["review_id"]:
            assert kwargs["columns"] == ["review_id", "label"]
            (field, op, values), = kwargs["filters"]
            assert (field, op) == ("review_id", "in")
            assert set(values) == allowed
            requests.append(path)
        return read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", check_filter)
    labels = load_labels("mini", ("train",), root)
    assert len(requests) == 1 and set(labels.review_id) == allowed


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_labels_follow_review_order_with_shuffled_split(tmp_path, reviews, split, fmt):
    d = tmp_path / "mini"
    r = reviews.sample(frac=1, random_state=3).reset_index(drop=True)
    r.loc[:5, "text"] = "review\nhai dòng"
    write_table(r, d, "reviews", fmt=fmt)
    write_table(split, d, "split", fmt=fmt)
    expected = r.merge(read_table(d, "split"), on="review_id").query("split == 'val'")
    actual = load_labels("mini", ("val",), tmp_path)
    pd.testing.assert_frame_equal(actual, expected[["review_id", "split", "label"]].reset_index(drop=True))


def test_loader_hides_labels_and_guards_test(reviews, split, root):
    r = load_reviews("mini", root)
    assert len(r) == len(reviews) and not set(LABEL_COLS) & set(r.columns)
    assert {"split", "snapshot_id"} <= set(r.columns)
    y = load_labels("mini", root=root)
    assert set(y["split"]) == {"train", "val"}
    with pytest.raises(LeakageError, match="bước 6"):
        load_labels("mini", ("test",), root)
    n_test = int((split["split"] == "test").sum())
    assert len(load_labels("mini", ("test",), root, final_test=True)) == n_test


def test_loader_rejects_stale_split(reviews, split, tmp_path):
    write_table(split.iloc[:-1], write_slice(reviews, tmp_path, "mini"), "split")
    with pytest.raises(ValueError, match="make_split"):
        load_reviews("mini", tmp_path)


def test_prefixes_belong_to_one_branch():
    allp = [p for ps in FEATURE_PREFIXES.values() for p in ps]
    assert len(allp) == len(set(allp))


def test_save_features_writes_in_review_order(root):
    r = load_reviews("mini", root)
    f = pd.DataFrame({"review_id": r["review_id"], "beh_n": range(len(r)), "raw_gap": float("nan")})
    path = save_features(f.sample(frac=1, random_state=0), "behavior", "mini", root)
    assert path == root / "mini" / "feat_behavior.parquet"
    back = read_table(root / "mini", "feat_behavior")
    assert list(back["review_id"]) == list(r["review_id"]) and list(back["beh_n"]) == list(range(len(r)))
    assert back["raw_gap"].isna().all()


@pytest.mark.parametrize("change, msg", [
    (lambda f: f.iloc[1:], "không có dòng đặc trưng"),
    (lambda f: pd.concat([f, f.iloc[:1]]), "bị lặp"),
    (lambda f: f.assign(review_id=["la"] + list(f["review_id"][1:])), "không có trong bảng reviews"),
    (lambda f: f.assign(label=1), "nhãn"),
    (lambda f: f.assign(split="train"), "sai tiền tố"),
    (lambda f: f.assign(snapshot_id="2014-01-05"), "sai tiền tố"),
    (lambda f: f.rename(columns={"txt_len": "beh_len"}), "sai tiền tố"),
    (lambda f: f.assign(txt_kind="a"), "không phải số"),
    (lambda f: f.assign(txt_ratio=float("inf")), "vô cùng"),
    (lambda f: f[["review_id"]], "không có cột đặc trưng"),
])
def test_save_features_rejects_and_writes_nothing(root, change, msg):
    r = load_reviews("mini", root)
    f = pd.DataFrame({"review_id": r["review_id"], "txt_len": 1.0})
    with pytest.raises((SchemaError, LeakageError), match=msg):
        save_features(change(f), "text", "mini", root)
    assert not (root / "mini" / "feat_text.parquet").exists()


def test_save_features_rejects_unknown_branch(root):
    with pytest.raises(SchemaError, match="nhánh"):
        save_features(pd.DataFrame({"review_id": []}), "p1", "mini", root)


def test_load_features_joins_by_review_id(root):
    r = load_reviews("mini", root)
    value = pd.Series(range(len(r)), index=r["review_id"], dtype="float32")
    f = pd.DataFrame({"review_id": r["review_id"], "beh_n": value.to_numpy()})
    save_features(f, "behavior", "mini", root)
    # file của nhánh khác nằm theo thứ tự khác vẫn phải ghép đúng review
    g = f.rename(columns={"beh_n": "txt_n"}).sample(frac=1, random_state=0)
    g.to_parquet(root / "mini" / "feat_text.parquet", index=False)

    x = load_features("mini", ("behavior", "text"), root=root)
    y = load_labels("mini", root=root)
    assert list(x.columns) == ["review_id", "split", "beh_n", "txt_n"]
    assert list(x["review_id"]) == list(y["review_id"]) and list(x["split"]) == list(y["split"])   # không có Test
    assert (x["beh_n"].to_numpy() == value.loc[x["review_id"]].to_numpy()).all() and (x["beh_n"] == x["txt_n"]).all()

    with pytest.raises(FileNotFoundError, match="feat_graph"):
        load_features("mini", ("graph",), root=root)
    for bad in (g.iloc[1:], pd.concat([g.iloc[1:], g.iloc[[1]]])):       # thiếu một review, trùng một review
        bad.to_parquet(root / "mini" / "feat_text.parquet", index=False)
        with pytest.raises(SchemaError, match="feat_text"):
            load_features("mini", ("behavior", "text"), root=root)
