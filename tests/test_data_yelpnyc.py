"""Lát dữ liệu YelpNYC và kiểm timestamp chỉ có ngày."""
import pandas as pd
import pytest

from src.data.io import read_table
from src.data.mock import make_mock
from src.data.slices import id_digest, nyc_slice, slice_stats, write_slice
from src.data.snapshot import LeakageError, assert_date_only


@pytest.fixture(scope="module")
def reviews():
    r = make_mock(n_users=600, n_products=30, n_reviews=2500, n_groups=3, seed=7)["reviews"]
    r["timestamp"] = pd.to_datetime(r["timestamp"]).dt.normalize()
    return r.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)


def test_assert_date_only(reviews):
    assert_date_only(reviews["timestamp"])
    bad = reviews["timestamp"].copy()
    bad.iloc[5] = bad.iloc[5] + pd.Timedelta(hours=15)
    with pytest.raises(LeakageError, match="giờ trong ngày"):
        assert_date_only(bad)


def test_nyc_slice_takes_whole_products_and_writes(reviews, tmp_path):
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


def test_sources_from_zip_nested_and_temporary(tmp_path):
    """--zip lấy được file trong zip con; YelpZip đầy đủ chỉ nằm trong thư mục tạm, xlsx đã có thì không ghi đè."""
    import io
    import sys
    import zipfile
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_yelpnyc import sources_from_zip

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
