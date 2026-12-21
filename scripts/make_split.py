"""Bước 2: chia YelpNYC theo thời gian 70/15/15, gắn tuần, và tạo bộ phát triển.

    python scripts/make_split.py
    python scripts/make_split.py --other    # bước 6: chỉ gắn tuần cho yelpzip_other, mọi review là "test"

Đầu vào: data/interim/yelpnyc/reviews.parquet (từ scripts/make_yelpnyc.py). Không đọc cột nhãn khi chia.
Đầu ra:
    data/interim/yelpnyc/split.parquet                           review_id, split, snapshot_id
    data/interim/yelpnyc_dev/{reviews,snapshots,split}.parquet   nhà hàng chọn ngẫu nhiên, chỉ Train + Validation

Cách chia đã khóa: băm kết quả phải khớp `split.sha` và `dev.sha` trong configs/default.yaml, lệch thì không ghi gì.
"""
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.config import load_config, resolve
from src.data.io import read_table, write_table
from src.data.slices import id_digest, write_slice
from src.data.snapshot import LABEL_COLS
from src.data.temporal_split import assign_snapshot_cutoff, make_split_table, sample_dev_products


def check_sha(what: str, got: str, want: str | None) -> None:
    print(f"băm {what}: {got}")
    if want and got != want:
        raise SystemExit(f"{what}: băm {got} khác giá trị đã khóa {want} trong configs/default.yaml. Không ghi file nào.")


def other_region(cfg: dict) -> None:
    """Vùng ngoài NYC không dùng để train hay chọn tham số, nên cả bộ là "test": load_labels chặn nhãn như Test NYC."""
    d = resolve(cfg["dataset"]["interim_dir"]).parent / "yelpzip_other"
    r = pd.read_parquet(d / "reviews.parquet", columns=["review_id", "timestamp"])
    week = assign_snapshot_cutoff(r["timestamp"], cfg["snapshot"]["freq"]).dt.strftime("%Y-%m-%d")
    print("ghi", write_table(pd.DataFrame({"review_id": r["review_id"], "split": "test", "snapshot_id": week}), d, "split"))


def main():
    cfg = load_config()
    if "--other" in sys.argv[1:]:
        return other_region(cfg)
    interim = resolve(cfg["dataset"]["interim_dir"])
    reviews = read_table(interim, "reviews")
    unlabeled = reviews.drop(columns=LABEL_COLS)

    s = cfg["split"]
    split = make_split_table(unlabeled, s["train"], s["val"], s["test"], cfg["snapshot"]["freq"])
    check_sha("split", id_digest(split["review_id"] + "|" + split["split"] + "|" + split["snapshot_id"]), s.get("sha"))

    d = cfg["dev"]
    products = sample_dev_products(unlabeled, split, d["n_products"], cfg["seed"])
    keep = reviews["product_id"].isin(products) & reviews["review_id"].isin(
        split.loc[split["split"] != "test", "review_id"])
    dev = reviews[keep].reset_index(drop=True)
    check_sha("dev", id_digest(dev["review_id"]), d.get("sha"))

    print("ghi", write_table(split, interim, "split"))
    out = write_slice(dev, interim.parent, d["name"], cfg["snapshot"]["freq"])
    write_table(split[split["review_id"].isin(dev["review_id"])], out, "split")
    print("ghi", out)

    for name, r in ((interim.name, unlabeled), (d["name"], dev)):
        t = r.merge(split, on="review_id").groupby("split")["timestamp"].agg(["size", "min", "max"])
        t["share"] = (t["size"] / len(r)).round(4)
        print(f"\n{name}: {len(r):,} review, {r['product_id'].nunique()} nhà hàng, {r['user_id'].nunique():,} user")
        print(t.reindex([x for x in ("train", "val", "test") if x in t.index]).to_string())


if __name__ == "__main__":
    main()
