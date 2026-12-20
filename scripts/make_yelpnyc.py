"""Bước 1: tách YelpZip thành bộ chính YelpNYC và phần ngoài NYC, từ file zip gốc.

    python scripts/make_yelpnyc.py --zip "đường/dẫn/Yelp-Dataset.zip"
    python scripts/make_yelpnyc.py --raw đường/dẫn/yelpzip.csv          # nếu đã có sẵn YelpZip đầy đủ

Với `--zip`, `yelpzip.csv` (608,458 review) chỉ được giải nén vào thư mục tạm và bị xóa ngay sau khi tạo xong.
`Yelp Metadata.xlsx` của YelpNYC (~10 MB, để nhận ra nhà hàng NYC) được giải nén vào data/raw/yelpnyc/ nếu chưa có.

Đầu ra: data/interim/{yelpnyc,yelpzip_other}/{reviews,snapshots}.parquet, reports/data_quality_yelpnyc.md,
outputs/yelpnyc/slices_manifest.json. `yelpzip_other` để dành cho bước 6: script không in hay ghi tỷ lệ nhãn của nó.
"""
import argparse
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.config import PROJECT_ROOT, resolve
from src.data.quality import profile, to_markdown
from src.data.raw_loaders import load_yelpzip_csv
from src.data.slices import nyc_slice, other_slice, slice_stats, write_slice

FULL_CSV, NYC_XLSX = "yelpzip.csv", "Yelp Metadata.xlsx"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nyc_products(z: pd.DataFrame, xlsx: Path, out_dir: Path) -> list[str]:
    """product_id trong YelpZip ứng với 923 nhà hàng của YelpNYC. Hai bộ dùng mã khác nhau, nên ghép theo dấu vân tay:
    multiset (ngày, số sao) các review của từng nhà hàng. Khớp chính xác trước; phần còn lại lấy nhà hàng YelpZip
    trùng nhiều nhất nếu mức trùng >= 90%."""
    cache = out_dir / "nyc_products.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["product_ids"]
    import openpyxl
    from collections import Counter
    ws = openpyxl.load_workbook(xlsx, read_only=True)["Sheet2"]
    m = pd.DataFrame(list(ws.iter_rows(min_row=2, values_only=True)),
                     columns=["user", "prod", "rating", "label", "date"])
    m["key"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d") + "|" + m["rating"].astype(float).astype(int).astype(str)
    zk = pd.to_datetime(z["timestamp"]).dt.strftime("%Y-%m-%d") + "|" + z["rating"].astype(int).astype(str)
    km = {p: Counter(g) for p, g in m["key"].groupby(m["prod"])}       # apply() sẽ bung dict thành Series
    kz = {p: Counter(g) for p, g in zk.groupby(z["product_id"])}
    inv = {}
    for p, c in kz.items():
        inv.setdefault(hash(tuple(sorted(c.items()))), []).append(p)
    matched, rest = {}, []
    for p, c in km.items():
        cand = inv.get(hash(tuple(sorted(c.items()))), [])
        (matched.__setitem__(p, cand[0]) if len(cand) == 1 else rest.append(p))
    used = set(matched.values())
    free = [p for p in kz if p not in used]
    n_fuzzy = 0
    for p in rest:
        c = km[p]
        best, score = None, 0.0
        for q in free:
            ov = sum((c & kz[q]).values()) / max(sum(c.values()), sum(kz[q].values()))
            if ov > score:
                best, score = q, ov
        if best is not None and score >= 0.9:
            matched[p] = best
            free.remove(best)
            n_fuzzy += 1
    ids = sorted(matched.values())
    cache.write_text(json.dumps({"product_ids": ids, "n_nyc": len(km), "n_exact": len(matched) - n_fuzzy,
                                 "n_fuzzy": n_fuzzy}, ensure_ascii=False), encoding="utf-8")
    log(f"  ghép YelpNYC: {len(matched)}/{len(km)} nhà hàng ({len(matched) - n_fuzzy} chính xác, {n_fuzzy} gần đúng)")
    return ids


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
    log(f"  {len(full):,} review ")

    log("nhận diện nhà hàng YelpNYC")
    nyc_ids = nyc_products(full[["product_id", "timestamp", "rating"]], xlsx, work)
    match = json.loads((work / "nyc_products.json").read_text(encoding="utf-8"))
    log(f"  {len(nyc_ids)} nhà hàng ({match['n_exact']} khớp chính xác, {match['n_fuzzy']} gần đúng / {match['n_nyc']})")
    nyc = nyc_slice(full, nyc_ids)
    other = other_slice(full, nyc_ids)
    del full
    out = write_slice(nyc, interim, "yelpnyc", freq)
    log(f"  ghi {out} ({len(nyc):,} review)")
    out = write_slice(other, interim, "yelpzip_other", freq)
    log(f"  ghi {out} ({len(other):,} review)")
    other_stats = slice_stats(other)
    del other_stats["filtered_rate"]
    shared = other["user_id"].isin(set(nyc["user_id"]))
    other_stats["users_also_in_nyc"] = other.loc[shared, "user_id"].nunique() / other["user_id"].nunique()
    other_stats["reviews_by_users_also_in_nyc"] = float(shared.mean())
    (PROJECT_ROOT / "reports" / "data_quality_yelpnyc.md").write_text(to_markdown(profile(nyc), "yelpnyc"),
                                                                      encoding="utf-8")
    stats = slice_stats(nyc)
    (work / "slices_manifest.json").write_text(json.dumps({"freq": freq, "nyc_match": match, "yelpnyc": stats,
                                                          "yelpzip_other": other_stats}, indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
    log(f"  băm review_id: yelpnyc {stats['review_id_sha']}, yelpzip_other {other_stats['review_id_sha']}")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="Yelp-Dataset.zip: YelpZip đầy đủ được giải nén tạm rồi xóa")
    src.add_argument("--raw", help="yelpzip.csv (YelpZip đầy đủ) có sẵn trên máy")
    ap.add_argument("--nyc-xlsx", default="data/raw/yelpnyc/Yelp Metadata.xlsx")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--freq", default="W")
    ap.add_argument("--work-dir", default="outputs/yelpnyc")
    a = ap.parse_args()
    xlsx, interim, work = resolve(a.nyc_xlsx), resolve(a.interim), resolve(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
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
