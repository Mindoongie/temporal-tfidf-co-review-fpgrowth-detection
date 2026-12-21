"""Gói dữ liệu của giao diện: không lộ Test hay mã user, bốn điều kiện dừng đều chặn được, số ghi ra khớp bảng gốc."""
import base64
import json
import re
import shutil
import subprocess
import sys
from html import unescape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_ui_data as ui  # noqa: E402

from src.anomaly.temporal import temporal_features  # noqa: E402
from src.behavior.behavior_features import behavior_features  # noqa: E402
from src.data.dataset import load_features, load_labels, load_reviews, save_features  # noqa: E402
from src.data.io import write_table  # noqa: E402
from src.data.mock import make_mock  # noqa: E402
from src.data.slices import write_slice  # noqa: E402
from src.data.snapshot import LABEL_COLS  # noqa: E402
from src.data.temporal_split import make_split_table  # noqa: E402
from src.eval.baseline import predict_baseline, train_baseline  # noqa: E402
from src.eval.metrics import compute_all_metrics, find_best_threshold  # noqa: E402
from src.patterns.attributes import review_items  # noqa: E402
from src.text.near_duplicates import near_duplicate_pairs  # noqa: E402
from src.text.preprocess import clean_text  # noqa: E402
from src.text.text_features import TextFeatureExtractor  # noqa: E402
from test_web import CHROME, WEB  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Dữ liệu giả đủ ba tập, đi qua đúng các bước 2, 3, 5, và số "đã công bố" tính độc lập với script."""
    root = tmp_path_factory.mktemp("interim")
    mock = make_mock(n_users=500, n_products=25, n_reviews=2500, n_groups=6, seed=5)["reviews"]
    # Bốn user cùng chấm 5 sao ba nhà hàng trong một tuần Validation: P5 phải phát cảnh báo
    monday = (mock["timestamp"].quantile(0.77) - pd.offsets.Week(weekday=0)).normalize()
    group = pd.DataFrame([{"user_id": f"g{u}", "product_id": f"q{p}", "timestamp": monday + pd.Timedelta(days=p), "rating": 5,
                           "text": f"wonderful dinner number {u} at place {p} with friends, we will surely come back again next month", "label": u % 2} for u in range(4) for p in range(3)])
    group["review_id"], group["dataset"], group["label_raw"] = [f"group_{i}" for i in range(len(group))], "mock", group["label"].astype(str)
    mock = pd.concat([mock, group.astype(mock.dtypes[group.columns].to_dict())], ignore_index=True)
    write_table(make_split_table(mock.drop(columns=LABEL_COLS)), write_slice(mock, root, "mini"), "split")
    r = load_reviews("mini", root)
    clean = [clean_text(t) for t in r["text"]]
    pairs = near_duplicate_pairs(r, clean)
    train = (r["split"] == "train").to_numpy()
    text = TextFeatureExtractor(svd_components=5, min_df=2).fit(r[train]).transform(r, clean, pairs)
    for branch, f in (("behavior", behavior_features(r)), ("text", text), ("anomaly", temporal_features(r))):
        save_features(f, branch, "mini", root)
    ids = r["review_id"].to_numpy()
    pairs = pairs.assign(review_id_1=ids[pairs.pop("i")], review_id_2=ids[pairs.pop("j")])
    # Dữ liệu giả không có sẵn cặp vắt qua Test, thêm một cặp để kiểm được việc lọc
    across = {"jaccard": 1.0, "same_user": False, "review_id_1": ids[0], "review_id_2": ids[(r["split"] == "test").to_numpy()][0]}
    pd.concat([pairs, pd.DataFrame([across])], ignore_index=True).to_parquet(root / "pairs.parquet")

    x, y = load_features("mini", ("behavior", "text", "anomaly"), root=root), load_labels("mini", root=root)
    tr, label = (x["split"] == "train").to_numpy(), y["label"].astype(int).to_numpy()
    use = [c for c in x if c.startswith(("beh_", "raw_", "prd_", "txt_"))]
    model = train_baseline(x.loc[tr, use], label[tr], "lightgbm", {"n_estimators": 20})
    score = predict_baseline(model, x[~tr])
    model["threshold"], _, precision, recall = find_best_threshold(label[~tr], score)
    joblib.dump(model, root / "model.joblib")
    items = review_items(r[train].reset_index(drop=True))
    some = items["số sao=5"] & items["user có=1 review"]
    rules = pd.DataFrame([{"rule": "số sao: 5 + user có: 1 review", "train_n": some.sum(), "train_n_target": label[tr][some].sum()}])

    bundle = ui.build("mini", root, root / "pairs.parquet", root / "model.joblib")
    places = bundle["tables"]["alerts"].assign(product_id=lambda d: d["products"].str.split(",")).explode("product_id")
    expected = {"ap": compute_all_metrics(label[~tr], score, k_values=[])["average_precision"], "precision": precision, "recall": recall,
                "alerts": places.drop(columns=["alert_id", "products"]), "rules": rules}
    return {"reviews": r, "labels": y, "bundle": bundle, "expected": expected, "pairs": pd.read_parquet(root / "pairs.parquet"), "root": root}


@pytest.fixture(scope="module")
def files(made):
    out = ui.write(made["bundle"], ui.check(made["bundle"], made["expected"]), made["root"] / "ui")
    return {p.relative_to(out).as_posix()[:-3]: p.read_text(encoding="utf-8") for p in out.rglob("*.js")}


def content(files, name):
    head = f'UI["{name}"]='
    assert files[name].startswith(head)
    return json.loads(files[name].removeprefix(head).removesuffix(";\n"))


def broken(made, table, change):
    """Bản sao của gói với một bảng bị sửa."""
    tables = made["bundle"]["tables"]
    return {**made["bundle"], "tables": {**tables, table: change(tables[table].copy())}}


def test_no_test_review_and_no_user_id_in_any_file(made, files):
    r = made["reviews"]
    test, seen = r[r["split"] == "test"], r[r["split"] != "test"]
    ids = made["pairs"][["review_id_1", "review_id_2"]].isin(set(test["review_id"]))
    assert len(test) and ids.any(axis=1).any()              # dữ liệu giả phải có cặp chạm Test thì phép thử mới có nghĩa
    words = set(re.findall(r'"([\w-]+)"', "\n".join(files.values())))
    assert set(seen["review_id"]) <= words
    assert not words & set(test["review_id"]) and not words & set(r["user_id"])
    assert "user_id" not in "".join(files.values())


def test_stops_when_test_leaks(made):
    leaked = next(iter(made["bundle"]["test_ids"]))
    for table, column in (("reviews", "review_id"), ("texts", "review_id"), ("pairs", "review_id_2"), ("contrib", "review_id"), ("items", "review_id")):
        def put(d, column=column):
            d[column] = [leaked, *d[column].iloc[1:]]
            return d
        with pytest.raises(ValueError, match="thuộc Test"):
            ui.check(broken(made, table, put), made["expected"])
    with pytest.raises(ValueError, match="user_id"):
        ui.check(broken(made, "alert_edges", lambda d: d.assign(user_id="u1")), made["expected"])


@pytest.mark.parametrize("name", ["ap", "precision", "recall"])
def test_stops_when_scores_differ(made, name):
    ui.check(made["bundle"], {**made["expected"], name: made["expected"][name] + 0.0004})
    with pytest.raises(ValueError, match=name):
        ui.check(made["bundle"], {**made["expected"], name: made["expected"][name] + 0.0006})


def test_stops_when_alerts_differ(made):
    alerts = made["expected"]["alerts"]
    assert len(made["bundle"]["tables"]["alerts"]) > 0
    for wrong in (alerts.iloc[1:], alerts.assign(size=alerts["size"] + 1), alerts.assign(density=alerts["density"] + 0.01)):
        with pytest.raises(ValueError, match="cảnh báo P5"):
            ui.check(made["bundle"], {**made["expected"], "alerts": wrong})


def test_stops_when_contributions_do_not_add_up(made):
    with pytest.raises(ValueError, match="đóng góp"):
        ui.check(broken(made, "contrib", lambda d: d.assign(content=d["content"] + 0.001)), made["expected"])


def test_stops_when_rule_counts_differ(made):
    rules = made["expected"]["rules"]
    with pytest.raises(ValueError, match="luật"):
        ui.check(made["bundle"], {**made["expected"], "rules": rules.assign(train_n=rules["train_n"] + 1)})


def test_never_replaces_a_folder_it_did_not_make(made, tmp_path):
    (tmp_path / "ui").mkdir()
    (tmp_path / "ui" / "note.txt").write_text("x")
    with pytest.raises(ValueError, match="không ghi đè"):
        ui.write(made["bundle"], {}, tmp_path / "ui")
    assert (tmp_path / "ui" / "note.txt").exists()


def test_files_agree_with_the_tables(made, files):
    r = made["reviews"].merge(made["labels"][["review_id", "label"]], on="review_id").set_index("review_id")
    manifest, index = content(files, "manifest"), content(files, "index")
    assert sum(p[1] for p in manifest["places"]) == len(r) and manifest["nVal"] == (r["split"] == "val").sum() == len(index["id"])
    assert [r.at[i, "label"] for i in index["id"]] == index["hidden"] and index["rank"] == sorted(index["rank"])
    assert all(len(t.split()) <= ui.EXCERPT for t in index["excerpt"])
    for place, *_ in manifest["places"]:
        d, texts = content(files, f"r/{place}"), content(files, f"t/{place}")
        assert [r.at[i, "label"] for i in d["id"]] == d["hidden"] and d["day"] == sorted(d["day"])
        assert [" ".join(r.at[i, "text"].split()) for i in d["id"]] == texts
        assert sum(d["weeks"]["n"]) == len(d["id"]) and sum(d["weeks"]["hidden"]) == sum(d["hidden"])
        assert [w is not None for w in d["why"]] == [bool(v) for v in d["val"]]


def test_user_history_is_complete(made, files):
    r = made["reviews"][made["reviews"]["split"] != "test"]
    want = r.groupby("user_id")["review_id"].agg(frozenset)
    got = {frozenset(e[0] for e in h) for f in range(ui.USER_FILES) for h in content(files, f"u/{f}").values()}
    assert got == {s for s in want if len(s) > 1}


def test_packed_items_keep_every_attribute(made, files):
    """Giải mã giống hệt trình duyệt rồi đếm lại, chỉ có review Train."""
    p, t = content(files, "items"), made["bundle"]["tables"]["items"]
    codes, per_user = (np.frombuffer(base64.b64decode(p[k]), kind) for k, kind in (("codes", "<u4"), ("perUser", "<u2")))
    assert len(codes) == per_user.sum() == (made["reviews"]["split"] == "train").sum() and len(per_user) == t["user_key"].nunique()
    for a in p["attrs"]:
        for k, v in enumerate(a["values"]):
            hit = (codes >> a["shift"]) & a["mask"] == k
            col = t[f"{a['name']}={v}"].to_numpy()
            assert (hit.sum(), (codes[hit] & 1).sum()) == (col.sum(), t["label"].to_numpy()[col].sum())


# ---------------------------------------------------------------- mở gói giả bằng trình duyệt
@pytest.fixture(scope="module")
def site(made):
    """Bản sao của trang web cạnh gói giả. Mã user được cộng thêm 7 triệu để tìm ra ngay nếu nó hiện lên màn hình."""
    tables = made["bundle"]["tables"]
    far = {k: d.assign(user_key=d["user_key"] + 7_000_000) if "user_key" in d else d for k, d in tables.items()}
    root = made["root"] / "site"
    shutil.copytree(WEB, root / "frontend" / "web")
    (root / "outputs").mkdir()
    ui.write({**made["bundle"], "tables": far}, ui.check(made["bundle"], made["expected"]), root / "outputs" / "ui")
    return root / "frontend" / "web" / "index.html"


REVIEW_PAGE = ["Bộ lọc Yelp", "Vì sao mô hình xếp như vậy", "Lịch sử của User A", "Mô hình gắn cờ"]
PLACE_PAGE = ["Số review mỗi tuần", "Điểm z đột biến", "User B, có"]


def dom(page, address, profile):
    out = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}", "--virtual-time-budget=5000",
                          "--dump-dom", page.as_uri() + address], capture_output=True, encoding="utf-8", timeout=60).stdout
    return re.sub(r"<(script|style)\b.*?</\1>", "", out, flags=re.S)


@pytest.mark.skipif(CHROME is None, reason="không có Chrome hay Edge")
@pytest.mark.parametrize("address, expected", [
    ("#tra-cuu-review", REVIEW_PAGE), ("?chup-anh#tra-cuu-review", REVIEW_PAGE), ("#tra-cuu-nha-hang", PLACE_PAGE), ("?chup-anh#tra-cuu-nha-hang", PLACE_PAGE),
    ("#quan-he", ["User D", "Quán q0", "4 user, 3 quán", "Có review ở 12/12 ô"]),
    ("#luat", ["Chọn tối đa 5 đặc điểm", "không dùng để chọn luật hay tham số"])])
def test_lookup_pages_open_without_showing_user_keys(site, tmp_path, address, expected):
    page = dom(site, address, tmp_path)
    shown = unescape(re.sub(r"<[^>]+>", "", page))
    assert [s for s in expected if s not in shown] == []
    assert not re.search(r"NaN|undefined|null|\[object", shown)
    assert not re.search(r"700\d{4}|7\.00\d\.\d{3}|user_id|user_key", page)          # cả thuộc tính lẫn chú thích
    quotes = [unescape(q).split() for q in re.findall(r'<p class="quote[^"]*"[^>]*>(.*?)</p>', page, flags=re.S)]
    if "tra-cuu" in address:
        assert quotes and (max(map(len, quotes)) <= ui.EXCERPT) == ("chup-anh" in address)


@pytest.mark.skipif(CHROME is None, reason="không có Chrome hay Edge")
@pytest.mark.parametrize("address, still", [("#tra-cuu-review", "Xem từng review"), ("#tra-cuu-nha-hang", "Một nhà hàng theo thời gian"),
                                           ("#quan-he", "59/64"), ("#luat", "431/443")])
def test_missing_bundle_shows_the_command(tmp_path, address, still):
    shutil.copytree(WEB, tmp_path / "frontend" / "web")
    shown = unescape(re.sub(r"<[^>]+>", "", dom(tmp_path / "frontend" / "web" / "index.html", address, tmp_path / "chrome")))
    assert "python scripts/make_ui_data.py" in shown and still in shown and "Đang mở dữ liệu" not in shown


def test_script_never_opens_the_final_sets():
    text = (ROOT / "scripts" / "make_ui_data.py").read_text(encoding="utf-8")
    assert not re.search(r"final_test|evaluate_test|evaluate_other_region|yelpzip_other|train_baseline", text)
