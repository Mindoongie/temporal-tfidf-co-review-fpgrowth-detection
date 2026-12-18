"""TV1 · GĐ3 — tạo lát YelpNYC (interim đầy đủ) cho thí nghiệm Scalability: 67k → YelpNYC theo chốt.md.

    python scripts/make_scale_slices.py --zip "đường/dẫn/Yelp-Dataset.zip"
    python scripts/make_scale_slices.py --raw đường/dẫn/yelpzip.csv          # nếu đã có sẵn YelpZip đầy đủ

Nhóm chỉ dùng hai bộ: `yelpzip` (67k, tạo bằng scripts/make_sub_from_zip.py + scripts/ingest_raw.py) và
`yelpnyc` (script này). Để lấy được lát YelpNYC cần đọc YelpZip đầy đủ (608,458 review), nhưng file đó KHÔNG được
giữ lại trong repo: với `--zip`, `yelpzip.csv` chỉ được giải nén vào một thư mục tạm và bị xóa ngay sau khi tạo xong.
`Yelp Metadata.xlsx` của YelpNYC (~10 MB, để nhận ra nhà hàng NYC) được giải nén vào data/raw/yelpnyc/ nếu chưa có.

Đầu ra: data/interim/yelpnyc/{reviews,snapshots}.parquet, reports/data_quality_yelpnyc.md,
reports/tv1_stage3_slices.md, outputs/tv1_stage3/slices_manifest.json.
Chạy pipeline trên lát:  python scripts/run_pipeline.py --dataset yelpnyc
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

import _bootstrap  # noqa: F401

from drm.config import PROJECT_ROOT, resolve
from drm.io import read_table
from drm.quality import profile, to_markdown
from drm.raw_loaders import load_yelpzip_csv
from drm.slices import SLICE_ORDER, nyc_slice, slice_stats, write_slice

sys.path.insert(0, str(Path(__file__).resolve().parent))

FULL_CSV, NYC_XLSX = "yelpzip.csv", "Yelp Metadata.xlsx"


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


def extract_named(zip_path: Path, names: set[str], out: Path) -> dict[str, Path]:
    """Tìm các file theo tên trong zip, kể cả trong zip con, ghi vào `out` với tên cố định."""
    found: dict[str, Path] = {}
    stack = [zip_path]
    while stack and len(found) < len(names):
        with zipfile.ZipFile(stack.pop()) as z:
            for info in z.infolist():
                name = PurePosixPath(info.filename).name
                if info.is_dir() or name.startswith("._"):
                    continue
                if name in names and name not in found:
                    dest = found[name] = out / name
                elif name.lower().endswith(".zip"):
                    dest = out / f"nested_{len(list(out.iterdir()))}.zip"
                    stack.append(dest)
                else:
                    continue
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    return found


def sources_from_zip(zip_path: Path, xlsx: Path, tmp: Path) -> Path:
    """Giải nén YelpZip đầy đủ vào `tmp` (bị xóa sau khi dùng) và Yelp Metadata.xlsx vào `xlsx` nếu chưa có.
    Trả về đường dẫn yelpzip.csv tạm."""
    want = {FULL_CSV} | (set() if xlsx.exists() else {NYC_XLSX})
    found = extract_named(zip_path, want, tmp)
    absent = sorted(want - set(found))
    if absent:
        raise FileNotFoundError(f"{zip_path} không có {absent}")
    if NYC_XLSX in found:
        xlsx.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(found[NYC_XLSX]), str(xlsx))
        log(f"giải nén {NYC_XLSX} -> {xlsx}")
    return found[FULL_CSV]


def build(raw: Path, xlsx: Path, interim: Path, work: Path, freq: str) -> None:
    log(f"đọc YelpZip đầy đủ: {raw}")
    full = load_yelpzip_csv(raw, "yelpzip")
    log(f"  {len(full):,} review (chỉ dùng để lọc nhà hàng YelpNYC, không ghi lại)")

    log("nhận diện nhà hàng YelpNYC (hàm ghép của TV2)")
    from tv2_stage3_scale import nyc_products
    nyc_ids = nyc_products(full[["product_id", "timestamp", "rating"]], xlsx, work)
    match = json.loads((work / "nyc_products.json").read_text(encoding="utf-8"))
    log(f"  {len(nyc_ids)} nhà hàng ({match['n_exact']} khớp chính xác, {match['n_fuzzy']} gần đúng / {match['n_nyc']})")
    nyc = nyc_slice(full, nyc_ids)
    del full
    out = write_slice(nyc, interim, "yelpnyc", freq)
    log(f"  ghi {out} ({len(nyc):,} review)")
    (PROJECT_ROOT / "reports" / "data_quality_yelpnyc.md").write_text(to_markdown(profile(nyc), "yelpnyc"),
                                                                      encoding="utf-8")
    write_reports(interim, work, freq, match, nyc)


def write_reports(interim: Path, work: Path, freq: str, match: dict, nyc) -> None:
    base = read_table(interim / "yelpzip", "reviews")
    rows, manifest = [], {"freq": freq, "nyc_match": match, "slices": {}}
    for name, df in zip(SLICE_ORDER, (base, nyc)):
        st = slice_stats(df)
        st["n_snapshots"] = len(read_table(interim / name, "snapshots"))
        manifest["slices"][name] = st
        rows.append({"name": name, **st})
    overlap = int(nyc["review_id"].isin(set(base["review_id"])).sum())
    manifest["overlap_yelpnyc_with_yelpzip_67k"] = overlap
    (work / "slices_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# TV1 · GĐ3 — Lát dữ liệu tăng dần quy mô", "",
          "Theo `chốt.md`, lát cắt tăng dần đi từ cỡ YelpChi lên YelpNYC (~359k). Nhóm chốt hai bộ: bộ chính 67k "
          "(`yelpzip`, cắt từ YelpZip đúng cỡ YelpChi) và `yelpnyc`. Mọi kết quả mô hình (AUC/AP) lấy từ bộ 67k; "
          "`yelpnyc` chỉ dùng để đo quy mô và kiểm tra giao thức.", "",
          "Tạo `yelpnyc` bằng `python scripts/make_scale_slices.py --zip <Yelp-Dataset.zip>`. YelpZip đầy đủ chỉ được "
          "giải nén tạm để lọc nhà hàng NYC rồi xóa, không giữ trong `data/`. Lát là bộ interim đầy đủ (nhãn + văn "
          "bản, schema REVIEWS, cùng kiểu `review_id` với bộ 67k) ở `data/interim/yelpnyc/`, chạy được pipeline "
          "(`python scripts/run_pipeline.py --dataset yelpnyc`) và các script đo tài nguyên của TV2/TV4.", "",
          fmt_table(rows), "",
          f"- `yelpnyc`: nhà hàng YelpZip ghép với {match['n_nyc']} nhà hàng của `YelpNYC/Yelp Metadata.xlsx` theo dấu "
          f"vân tay (ngày, số sao) bằng hàm của TV2: {match['n_exact'] + match['n_fuzzy']}/{match['n_nyc']} nhà hàng "
          f"({match['n_exact']} khớp chính xác, {match['n_fuzzy']} khớp ≥ 90%). Lát lấy trọn review của các nhà hàng "
          f"đó: {len(nyc):,} review, so với 359,052 review của bản YelpNYC gốc (9 nhà hàng không ghép được nằm trong "
          "phần chênh này).",
          f"- Hai bộ không giao nhau ({overlap:,} review chung): bộ 67k được cắt từ phần YelpZip không dính YelpNYC.",
          "- `review_id SHA` là băm tập review_id: hai máy tạo lát giống nhau thì giá trị trùng nhau.",
          "- Kiểm tra giao thức snapshot trên từng bộ: [`tv1_stage3_protocol_audit.md`](tv1_stage3_protocol_audit.md).",
          ""]
    p = PROJECT_ROOT / "reports" / "tv1_stage3_slices.md"
    p.write_text("\n".join(md), encoding="utf-8")
    log(f"báo cáo: {p}")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="Yelp-Dataset.zip: YelpZip đầy đủ được giải nén tạm rồi xóa")
    src.add_argument("--raw", help="yelpzip.csv (YelpZip đầy đủ) có sẵn trên máy")
    ap.add_argument("--nyc-xlsx", default="data/raw/yelpnyc/Yelp Metadata.xlsx")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--freq", default="W")
    ap.add_argument("--work-dir", default="outputs/tv1_stage3")
    a = ap.parse_args()
    xlsx, interim, work = resolve(a.nyc_xlsx), resolve(a.interim), resolve(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if not (interim / "yelpzip" / "reviews.parquet").exists():
        ap.error(f"chưa có bộ 67k ở {interim / 'yelpzip'}: chạy scripts/make_sub_from_zip.py rồi scripts/ingest_raw.py")
    if a.raw:
        if not xlsx.exists():
            ap.error(f"thiếu {xlsx}: dùng --zip hoặc giải nén {NYC_XLSX} từ YelpNYC.zip")
        build(resolve(a.raw), xlsx, interim, work, a.freq)
        return
    interim.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=interim.parent) as tmp:     # cùng ổ đĩa, tự xóa khi xong
        raw = sources_from_zip(Path(a.zip), xlsx, Path(tmp))
        log(f"giải nén tạm {FULL_CSV} -> {raw}")
        build(raw, xlsx, interim, work, a.freq)
    log(f"đã xóa {FULL_CSV} tạm")


if __name__ == "__main__":
    main()
