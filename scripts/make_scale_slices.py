"""TV1 · GĐ3 — tạo các lát dữ liệu tăng dần quy mô (interim đầy đủ) cho thí nghiệm Scalability.

    python scripts/make_scale_slices.py
    python scripts/make_scale_slices.py --raw data/raw/yelpzip_full/yelpzip.csv --nyc-xlsx "data/raw/yelpnyc/Yelp Metadata.xlsx"

Đầu vào (không commit, đặt theo docs/data.md):
  * YelpZip đầy đủ `yelpzip.csv` (608,458 review) — trong Yelp_Dataset.zip.
  * `Yelp Metadata.xlsx` của YelpNYC — trong YelpNYC.zip lồng bên trong Yelp_Dataset.zip.
Đầu ra:
  * data/interim/<lát>/{reviews,snapshots}.parquet cho yelpzip_nonnyc, yelpnyc, yelpzip_full
    (bộ 67k `yelpzip` giữ nguyên, tạo bằng scripts/make_sub_from_zip.py + scripts/ingest_raw.py)
  * reports/data_quality_<lát>.md, reports/tv1_stage3_slices.md, outputs/tv1_stage3/slices_manifest.json
Chạy pipeline trên một lát:  python scripts/run_pipeline.py --dataset yelpnyc
"""
import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from drm.config import PROJECT_ROOT, resolve
from drm.io import read_table
from drm.quality import profile, to_markdown
from drm.raw_loaders import load_yelpzip_csv
from drm.slices import SLICE_ORDER, build_slices, slice_stats, write_slice

sys.path.insert(0, str(Path(__file__).resolve().parent))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_table(rows: list[dict]) -> str:
    head = ["Lát", "Review", "User", "Nhà hàng", "Khoảng thời gian", "Tỷ lệ bị lọc", "Review/user",
            "Review của user ≥3 review", "Review/nhà hàng", "Mốc tuần (không rỗng)", "review_id SHA"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([
            f"`{r['name']}`", f"{r['n_reviews']:,}", f"{r['n_users']:,}", f"{r['n_products']:,}",
            f"{r['start']} → {r['end']}", f"{r['filtered_rate']:.2%}", f"{r['reviews_per_user']:.2f}",
            f"{r['pct_reviews_by_users_ge3']:.1%}", f"{r['reviews_per_product']:.0f}", f"{r['n_snapshots']:,}",
            f"`{r['review_id_sha']}`"]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/yelpzip_full/yelpzip.csv")
    ap.add_argument("--nyc-xlsx", default="data/raw/yelpnyc/Yelp Metadata.xlsx")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--freq", default="W")
    ap.add_argument("--work-dir", default="outputs/tv1_stage3")
    a = ap.parse_args()
    raw, xlsx, interim, work = resolve(a.raw), resolve(a.nyc_xlsx), resolve(a.interim), resolve(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    log(f"đọc YelpZip đầy đủ: {raw}")
    full = load_yelpzip_csv(raw, "yelpzip")
    log(f"  {len(full):,} review")

    log("nhận diện nhà hàng YelpNYC (hàm ghép của TV2)")
    from tv2_stage3_scale import nyc_products
    nyc_ids = nyc_products(full[["product_id", "timestamp", "rating"]], xlsx, work)
    match = json.loads((work / "nyc_products.json").read_text(encoding="utf-8"))
    log(f"  {len(nyc_ids)} nhà hàng ({match['n_exact']} khớp chính xác, {match['n_fuzzy']} gần đúng / {match['n_nyc']})")

    slices = build_slices(full, nyc_ids)
    rows, manifest = [], {"freq": a.freq, "source": str(raw.name), "nyc_match": match, "slices": {}}
    base = read_table(interim / "yelpzip", "reviews")
    for name in SLICE_ORDER:
        df = base if name == "yelpzip" else slices[name]
        if name != "yelpzip":
            out = write_slice(df, interim, name, a.freq)
            log(f"  ghi {out} ({len(df):,} review)")
            md = to_markdown(profile(df), name)
            (PROJECT_ROOT / "reports" / f"data_quality_{name}.md").write_text(md, encoding="utf-8")
        st = slice_stats(df)
        st["n_snapshots"] = len(read_table(interim / name, "snapshots"))
        manifest["slices"][name] = st
        rows.append({"name": name, **st})

    ids67 = set(base["review_id"])
    overlap = {k: int(slices[k]["review_id"].isin(ids67).sum()) for k in ("yelpzip_nonnyc", "yelpnyc")}
    manifest["overlap_with_yelpzip_67k"] = overlap
    (work / "slices_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# TV1 · GĐ3 — Lát dữ liệu tăng dần quy mô", "",
          "Tạo bằng `python scripts/make_scale_slices.py`. Mỗi lát là một bộ interim đầy đủ (nhãn + văn bản, schema "
          "REVIEWS, `review_id` gốc của YelpZip) ở `data/interim/<lát>/`, chạy được pipeline "
          "(`python scripts/run_pipeline.py --dataset <lát>`) và các script đo tài nguyên của TV2/TV4. "
          "Mỗi lát lấy trọn review của các nhà hàng được chọn, nên mật độ đồng đánh giá là mật độ thật của bộ đó.", "",
          fmt_table(rows), "",
          f"- `yelpnyc`: nhà hàng YelpZip ghép với 923 nhà hàng của `YelpNYC/Yelp Metadata.xlsx` theo dấu vân tay "
          f"(ngày, số sao) bằng hàm của TV2: {match['n_exact'] + match['n_fuzzy']}/{match['n_nyc']} nhà hàng "
          f"({match['n_exact']} khớp chính xác, {match['n_fuzzy']} khớp ≥ 90%).",
          f"- `yelpzip` (bộ 67k của nhóm) được cắt từ phần YelpZip không dính YelpNYC: "
          f"{overlap['yelpzip_nonnyc']:,} review của nó nằm trong `yelpzip_nonnyc`, {overlap['yelpnyc']:,} nằm trong "
          "`yelpnyc`.",
          "- `review_id SHA` là băm tập review_id: hai máy tạo lát giống nhau thì giá trị trùng nhau.",
          "- Kiểm tra giao thức snapshot trên từng lát: [`tv1_stage3_protocol_audit.md`](tv1_stage3_protocol_audit.md).", ""]
    p = PROJECT_ROOT / "reports" / "tv1_stage3_slices.md"
    p.write_text("\n".join(md), encoding="utf-8")
    log(f"báo cáo: {p}")


if __name__ == "__main__":
    main()
