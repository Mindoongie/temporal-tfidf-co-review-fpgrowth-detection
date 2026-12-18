"""TV1 · GĐ3: tái lập (khóa cache, đồng nhất cấu hình), lát dữ liệu, rà soát giao thức snapshot."""
import json

import pandas as pd
import pytest
import yaml

from drm.config import PROJECT_ROOT
from drm.io import read_table
from drm.mock import make_mock
from drm.protocol_audit import (audit_date_only, audit_decision_points, audit_group_versions,
                                audit_snapshot_table, audit_split, decision_tv1, invariance_cutoffs,
                                time_of_day_demo)
from drm.repro import config_consistency, feature_inputs, file_sha, provenance
from drm.slices import SLICE_ORDER, id_digest, nyc_slice, slice_stats, write_slice
from drm.snapshot import LeakageError, assert_date_only, build_snapshots, make_cutoffs


@pytest.fixture(scope="module")
def reviews():
    r = make_mock(n_users=600, n_products=30, n_reviews=2500, n_groups=3, seed=7)["reviews"]
    r["timestamp"] = pd.to_datetime(r["timestamp"]).dt.normalize()
    return r.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)


@pytest.fixture(scope="module")
def pipe_cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- mốc T_k & dữ liệu có giờ
def test_assert_date_only(reviews):
    assert_date_only(reviews["timestamp"])
    bad = reviews["timestamp"].copy()
    bad.iloc[5] = bad.iloc[5] + pd.Timedelta(hours=15)
    with pytest.raises(LeakageError, match="giờ trong ngày"):
        assert_date_only(bad)
    assert not audit_date_only(reviews.assign(timestamp=bad))["ok"]


def test_decision_points_agree_on_date_only_data(reviews):
    res = audit_decision_points(reviews, "W")
    assert res["ok"], res
    assert set(res["mismatch_vs_TV1"]) == {"TV3", "TV4", "TV5"}


def test_time_of_day_demo_exposes_disagreement():
    demo = time_of_day_demo("W")
    midnight, afternoon = demo.iloc[0], demo.iloc[1]
    cols = demo.columns[1:]
    assert len({pd.Timestamp(midnight[c]).normalize() for c in cols}) == 1      # 00:00: mọi module cùng lô
    assert pd.Timestamp(afternoon["TV1 (make_cutoffs)"]).date() != pd.Timestamp(
        afternoon["TV5 (assign_snapshot_cutoff)"]).date()                       # 15:00: lệch lô
    assert pd.Timestamp(afternoon["TV3 (lsh_similarity)"]) < afternoon["timestamp"]


# --------------------------------------------------------------------------- bảng snapshot, split, nhóm
def test_snapshot_table_audit(reviews):
    good = audit_snapshot_table(reviews, build_snapshots(reviews, "W"), "W")
    assert good["ok"] and good["stored_matches"]
    stale = build_snapshots(reviews.iloc[:-200], "W")
    res = audit_snapshot_table(reviews, stale, "W")
    assert not res["ok"] and any("ingest lại" in i for i in res["issues"])


def test_split_boundaries_fall_between_batches(reviews, pipe_cfg):
    res = audit_split(reviews, pipe_cfg)
    assert res["ok"], res
    assert sum(res["n"].values()) == len(reviews)
    assert res["last_train_batch"] < res["first_val_batch"]


def test_group_versions_on_cutoff_grid(reviews):
    c = make_cutoffs(reviews["timestamp"], "W")
    on = [{"mined_through": c[10].strftime("%Y-%m-%dT00:00:00Z")}]
    off = [{"mined_through": (c[10] + pd.Timedelta(days=3)).strftime("%Y-%m-%dT00:00:00Z")}]
    assert audit_group_versions(reviews, on, "W")["ok"]
    assert not audit_group_versions(reviews, off, "W")["ok"]


def test_invariance_cutoffs_spread_and_exclude(reviews):
    cuts = invariance_cutoffs(reviews, 4, "W")
    assert len(cuts) == 4 and cuts == sorted(cuts)
    grid = set(make_cutoffs(reviews["timestamp"], "W"))
    assert all(x in grid for x in cuts)
    assert cuts[1] not in invariance_cutoffs(reviews, 4, "W", exclude=[cuts[1]])
    # trải theo số review: mỗi mốc quan sát được tỷ lệ review tăng dần, không dồn về đầu dòng thời gian
    seen = [(reviews["timestamp"] <= x).mean() for x in cuts]
    assert seen[0] > 0.1 and seen[-1] < 0.95


# --------------------------------------------------------------------------- tái lập
def _cfg_with(tmp_path, min_support):
    tx = tmp_path / f"tx_{min_support}.yaml"
    tx.write_text(yaml.safe_dump({"mining": {"min_support": min_support, "window_days": 28}}), encoding="utf-8")
    tcfg = tmp_path / "temporal.json"
    tcfg.write_text(json.dumps({"tau_days": 30}), encoding="utf-8")
    return {"stages": {"groups": {"enabled": True, "tx_config": str(tx)},
                       "temporal": {"enabled": True, "config": str(tcfg)}}}


def test_cache_inputs_follow_referenced_configs(tmp_path):
    a, b = feature_inputs(_cfg_with(tmp_path, 3)), feature_inputs(_cfg_with(tmp_path, 4))
    assert a["code"] == b["code"]
    assert a["tx_mining"] != b["tx_mining"]          # sửa mining của TV2 -> khóa cache đổi
    assert a["temporal_cfg"] == {"tau_days": 30}


def test_file_sha_ignores_line_endings(tmp_path):
    (tmp_path / "lf.txt").write_bytes(b"a\nb\n")
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    assert file_sha(tmp_path / "lf.txt") == file_sha(tmp_path / "crlf.txt")


def test_config_consistency(pipe_cfg):
    rep = config_consistency(pipe_cfg)
    assert all(v["consistent"] for v in rep.values()), rep
    bad = {**pipe_cfg, "snapshot_freq": "M"}
    assert not config_consistency(bad)["snapshot_freq"]["consistent"]


def test_provenance_fields(pipe_cfg):
    p = provenance(pipe_cfg, "abc")
    assert p["seed"] == pipe_cfg["seed"] and p["data_fingerprint"] == "abc"
    assert "configs/pipeline.yaml" in p["config_sha1"]
    assert {"python", "numpy", "pandas", "lightgbm"} <= set(p["versions"])


# --------------------------------------------------------------------------- lát dữ liệu
def test_nyc_slice_takes_whole_products_and_writes(reviews, tmp_path):
    assert SLICE_ORDER == ["yelpzip", "yelpnyc"]                 # phạm vi đã chốt: 67k -> YelpNYC
    prods = sorted(reviews["product_id"].unique())
    nyc_ids = prods[: len(prods) // 3]
    nyc = nyc_slice(reviews, nyc_ids)
    assert set(nyc["product_id"]) == set(nyc_ids)
    assert len(nyc) == reviews["product_id"].isin(nyc_ids).sum()   # trọn review của nhà hàng được chọn
    assert nyc["timestamp"].is_monotonic_increasing
    out = write_slice(nyc, tmp_path, "yelpnyc", "W")
    back = read_table(out, "reviews")
    assert len(back) == len(nyc)
    assert read_table(out, "snapshots")["n_batch"].sum() == len(back)
    st = slice_stats(back)
    assert st["n_reviews"] == len(back) and st["review_id_sha"] == id_digest(nyc["review_id"][::-1])


def test_write_slice_rejects_time_of_day(reviews, tmp_path):
    bad = reviews.copy()
    bad.loc[0, "timestamp"] = bad.loc[0, "timestamp"] + pd.Timedelta(hours=9)
    with pytest.raises(LeakageError):
        write_slice(bad, tmp_path, "bad")


def test_decision_tv1_matches_snapshot_batches(reviews):
    snaps = build_snapshots(reviews, "W")
    per = decision_tv1(reviews["timestamp"], "W").value_counts()
    assert per.reindex(pd.to_datetime(snaps["cutoff"])).fillna(0).astype(int).tolist() == snaps["n_batch"].tolist()


def test_sources_from_zip_nested_and_temporary(tmp_path):
    """--zip lấy được file trong zip con; YelpZip đầy đủ chỉ nằm trong thư mục tạm, xlsx đã có thì không ghi đè."""
    import io
    import sys
    import zipfile
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_scale_slices import sources_from_zip

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("Yelp Metadata.xlsx", b"meta")
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        z.writestr("yelpzip.csv", b"full")
        z.writestr("YelpNYC.zip", inner.getvalue())
    xlsx, tmp = tmp_path / "nyc" / "Yelp Metadata.xlsx", tmp_path / "tmp"
    tmp.mkdir()
    csv = sources_from_zip(tmp_path / "d.zip", xlsx, tmp)
    assert csv.parent == tmp and csv.read_bytes() == b"full"
    assert xlsx.read_bytes() == b"meta"
    xlsx.write_bytes(b"keep")
    tmp2 = tmp_path / "tmp2"
    tmp2.mkdir()
    sources_from_zip(tmp_path / "d.zip", xlsx, tmp2)
    assert xlsx.read_bytes() == b"keep"
