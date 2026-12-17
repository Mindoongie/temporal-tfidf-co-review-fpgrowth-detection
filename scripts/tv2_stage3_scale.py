"""TV2 · GĐ3 — Khả năng mở rộng của các bước TV2 (khai phá nhóm B3, đặc trưng cặp B2) theo quy mô dữ liệu.

    python scripts/tv2_stage3_scale.py                         # lát cắt từ data/raw/Yelp-Dataset/yelpzip.csv
    python scripts/tv2_stage3_scale.py --targets 67395 150000 --timeout 1200
    python scripts/tv2_stage3_scale.py --inputs a.parquet b.parquet     # dùng lát cắt có sẵn (vd của TV1)

Lát cắt (`--order`):
  * datasets (mặc định) — các bộ dữ liệu thật, mỗi bộ trọn vẹn: bộ 67k của pipeline (data/interim/yelpzip),
    YelpZip ngoài NYC, YelpNYC (nhà hàng NYC trong YelpZip, ghép với `YelpNYC/Yelp Metadata.xlsx` theo dấu vân tay
    ngày + số sao của từng nhà hàng), YelpZip đầy đủ. Mật độ đồng đánh giá là mật độ thật của từng bộ.
Hai cách dưới sắp thứ tự sản phẩm của YelpZip đầy đủ rồi lấy TOÀN BỘ review của k sản phẩm đầu (k nhỏ nhất đạt số
review mục tiêu `--targets`); các lát lồng nhau. Cả hai đều làm mất phần lớn review khác của user (YelpZip trải
nhiều vùng), nên lát nhỏ thưa hơn dữ liệu thật nhiều; chỉ dùng để đối chứng:
  * connected (mặc định) — tham lam theo độ kết nối, cùng thuật toán của scripts/make_sub_from_zip.py (bộ 67k mà
    pipeline đang dùng): mỗi bước thêm sản phẩm có nhiều reviewer đã xuất hiện ở các sản phẩm đã chọn nhất. Lát cắt
    vì vậy giữ mật độ đồng đánh giá giống dữ liệu thật của pipeline.
  * random — xáo ngẫu nhiên (seed cố định). Lát nhỏ khi đó rất thưa (gần như mỗi user một review), hầu như không có
    giao dịch đủ điều kiện, nên không đại diện; chỉ dùng để đối chứng.
Mục tiêu mặc định của hai cách này: 67,395 (cỡ YelpChi), 150,000, 359,052 (cỡ YelpNYC), toàn bộ.

Các bước đo, mỗi bước trong MỘT TIẾN TRÌNH CON riêng (Peak RSS của riêng bước đó), có giới hạn thời gian và
trần RAM (`--max-rss-mb`, mặc định 80% RAM còn trống lúc bắt đầu; vượt thì dừng và ghi "vượt RAM"):
  * oneshot  — dựng giao dịch + LCM một lần trên toàn bộ lát (mốc cuối): chi phí một lần khai phá.
  * weekly   — giao thức đầy đủ của pipeline: khai phá lại ở mọi mốc tuần trên dữ liệu đã quan sát.
  * pairs    — đặc trưng đồng đánh giá theo cặp (B2) theo mốc tuần.
Cấu hình khai phá là cấu hình mặc định (configs/pipeline.yaml + mục `mining` của configs/default.yaml).
Một bước đã quá thời gian / vượt giới hạn ở lát nhỏ thì bỏ qua ở các lát lớn hơn, trừ `weekly`: bước này ghi thời
gian từng mốc, nên khi quá `--weekly-timeout` thì ƯỚC LƯỢNG tổng thời gian bằng cách khớp thời gian mỗi mốc
= a + b × (số review đã quan sát ở mốc đó) trên các mốc đã xong rồi cộng phần dự đoán cho các mốc còn lại; sau đó
vẫn đo tiếp các lát lớn hơn.

Không nạp nhãn và không tính metric nào: đây chỉ là đo tài nguyên, nên không chạm tới giao thức Test.
Ghi ra outputs/tv2_stage3/scale/ (lát cắt parquet, scale.csv) và reports/tv2_stage3_scale.md.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from drm.config import PROJECT_ROOT
from drm.pipeline import log
from drm.snapshot import make_cutoffs
from tv2_stage3_sweep import TX_KEYS, base_tx, fmt, keep_awake, label, load_cfg, mining_cfg, peak_rss_mb, table

STEPS = ("oneshot", "pairs", "weekly")
STEP_NAMES = {"oneshot": "Khai phá một lần (mốc cuối)", "weekly": "Khai phá theo mốc tuần (giao thức pipeline)",
              "pairs": "Đặc trưng cặp B2 (theo mốc tuần)"}
COLS = ["review_id", "user_id", "product_id", "timestamp"]


# --------------------------------------------------------------------------- tiến trình con
def step_child(cfg_path: str, step: str, slice_path: str, out_json: str) -> None:
    from drm.stages.groups import mine_group_versions, mine_once
    from rmd.tv2.mining import MiningBudgetExceeded
    from rmd.tv2.pairs import pair_features

    cfg = load_cfg(cfg_path)
    r = pd.read_parquet(slice_path, columns=COLS)
    c = {k: base_tx(cfg)[k] for k in TX_KEYS}
    mcfg = mining_cfg(cfg, c)
    res = {"step": step, "status": "ok"}
    t = time.perf_counter()
    prog = Path(out_json + ".progress")

    marks: list = []

    class Progress(list):
        """stats_out ghi (số review quan sát, thời điểm xong) của từng mốc ra file, để bên ngoài ước lượng được
        tổng thời gian khi phải dừng vì quá thời gian."""
        def append(self, x):
            super().append(x)
            marks.append([int(x.get("n_reviews", 0)), round(time.perf_counter() - t, 3)])
            prog.write_text(json.dumps({"done": len(self), "elapsed": marks[-1][1], "marks": marks}),
                            encoding="utf-8")

    stats: list = Progress()
    try:
        if step == "oneshot":
            groups = mine_once(r, mcfg, stats)
            res.update(n_groups=len(groups), n_groups_found=stats[0]["n_groups"], n_tx=stats[0]["n_tx"],
                       seconds_lcm=stats[0]["seconds"])
        elif step == "weekly":
            versions = mine_group_versions(r, mcfg, stats_out=stats)
            st = pd.DataFrame(stats)
            res.update(n_versions=len(versions), n_cutoffs=len(st), n_tx=int(st["n_tx"].iloc[-1]),
                       seconds_lcm=float(st["seconds"].sum()), seconds_max_cutoff=float(st["seconds"].max()),
                       n_cutoffs_capped=int((st["n_groups"] > mcfg.max_groups).sum()))
        elif step == "pairs":
            pf = pair_features(r, cfg["snapshot_freq"])
            res.update(n_rows=len(pf))
        else:
            raise ValueError(step)
    except MiningBudgetExceeded as e:
        res.update(status="failed", error=str(e), n_cutoffs_done=len(stats))
    res.update(seconds=round(time.perf_counter() - t, 2), peak_rss_mb=round(peak_rss_mb(), 1))
    Path(out_json).write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")


def weekly_sizes(slice_path: Path, cfg_path: str) -> np.ndarray:
    """Số review đã quan sát ở từng mốc khai phá của giao thức theo mốc tuần (cùng quy tắc mine_group_versions)."""
    cfg = load_cfg(cfg_path)
    g = cfg["stages"]["groups"]
    ts = pd.to_datetime(pd.read_parquet(slice_path, columns=["timestamp"])["timestamp"]).sort_values().to_numpy()
    cut = make_cutoffs(pd.Series(ts), g.get("mining_freq", cfg["snapshot_freq"]))
    start = ts.min() + np.timedelta64(int(g["min_history_days"]), "D")
    cut = cut[cut >= start]
    return np.searchsorted(ts, cut.values, side="right").astype(float)


def slice_name(path: Path) -> str:
    return path.parent.name if path.stem == "reviews" else path.stem


def run_step(cfg_path: str, step: str, slice_path: Path, out_dir: Path, timeout: int, force: bool,
             max_rss_mb: float) -> dict:
    out_json = out_dir / f"{slice_name(slice_path)}__{step}.json"
    if out_json.exists() and not force and out_json.stat().st_mtime >= slice_path.stat().st_mtime:
        res = json.loads(out_json.read_text(encoding="utf-8"))
        if res['status'] == 'ok':
            log(f"    {step}: dùng kết quả đã đo ({res['status']}, {res.get('seconds', '')}s)")
            return res
    import psutil
    cmd = [sys.executable, str(Path(__file__).resolve()), "--pipeline", cfg_path, "--_step", step,
           "--_slice", str(slice_path), "--_out", str(out_json)]
    out_json.unlink(missing_ok=True)
    Path(str(out_json) + ".progress").unlink(missing_ok=True)
    err_path = out_dir / f"{slice_name(slice_path)}__{step}.log"
    t, peak, killed = time.perf_counter(), 0.0, None
    with open(err_path, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=ferr)
        ps = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                rss = ps.memory_info().rss / 2 ** 20
            except psutil.Error:
                rss = 0.0
            peak = max(peak, rss)
            if rss > max_rss_mb:
                killed = ("oom", f"vượt trần RAM {max_rss_mb:.0f} MB")
            elif time.perf_counter() - t > timeout:
                killed = ("timeout", f"quá {timeout}s")
            if killed:
                proc.kill()
                proc.wait()
                break
            time.sleep(0.5)
    if killed:
        res = {"step": step, "status": killed[0], "seconds": round(time.perf_counter() - t, 1),
               "peak_rss_mb": round(peak, 1), "error": killed[1]}
        prog = Path(str(out_json) + ".progress")
        if step == "weekly" and killed[0] == "timeout" and prog.exists():
            pr = json.loads(prog.read_text(encoding="utf-8"))
            sizes = weekly_sizes(slice_path, cfg_path)
            mk = np.asarray(pr["marks"], dtype=float)
            if len(mk) >= 10:
                dur = np.diff(np.concatenate([[0.0], mk[:, 1]]))
                b, a0 = np.polyfit(mk[:, 0], dur, 1)          # thời gian mỗi mốc ≈ a0 + b × số review quan sát
                rest = sizes[len(mk):]
                res.update(n_cutoffs_done=pr["done"], n_cutoffs=len(sizes),
                           est_seconds=round(pr["elapsed"] + float(np.sum(np.maximum(a0 + b * rest, 0))), 0))
                res["error"] += (f"; đã xong {pr['done']}/{len(sizes)} mốc trong {pr['elapsed']:.0f}s, ước lượng "
                                 f"tổng ≈ {res['est_seconds']:.0f}s")
        out_json.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        log(f"    {step}: DỪNG — {killed[1]} (sau {res['seconds']}s, RSS đỉnh {peak:.0f} MB)")
        return res
    if proc.returncode != 0 or not out_json.exists():
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        res = {"step": step, "status": "error", "error": tail.strip()[-800:]}
        log(f"    {step}: LỖI (exit {proc.returncode})\n{tail}")
        return res
    res = json.loads(out_json.read_text(encoding="utf-8"))
    log(f"    {step}: {res['status']} sau {res['seconds']}s, peak RSS {res['peak_rss_mb']} MB")
    return res


# --------------------------------------------------------------------------- lát cắt
def connected_order(df: pd.DataFrame) -> np.ndarray:
    """Thứ tự tham lam theo độ kết nối (như make_sub_from_zip.py): điểm = số reviewer đã thấy + kích thước chuẩn hóa."""
    from scipy import sparse
    u = pd.factorize(df["user_id"])[0]
    p, ids = pd.factorize(df["product_id"])
    M = sparse.csr_matrix((np.ones(len(df), np.int32), (u, p)))
    M.data[:] = 1
    C = M.tocsc()
    size = np.bincount(p)
    score, chosen, seen = np.zeros(len(ids)), np.zeros(len(ids), bool), np.zeros(M.shape[0], bool)
    order = []
    for _ in range(len(ids)):
        j = int(np.argmax(np.where(chosen, -np.inf, score + size / (size.max() + 1))))
        chosen[j] = True
        order.append(ids[j])
        members = C.indices[C.indptr[j]:C.indptr[j + 1]]
        new = members[~seen[members]]
        seen[new] = True
        if len(new):
            score += np.asarray(M[new].sum(axis=0)).ravel()
    return np.asarray(order)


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


def dataset_slices(raw: Path, xlsx: Path, out_dir: Path) -> list[Path]:
    from drm.raw_loaders import load_yelpzip_csv
    names = ["pipeline_67k", "yelpzip_ngoai_nyc", "yelpnyc", "yelpzip_full"]
    paths = [out_dir / f"slice_{n}.parquet" for n in names]
    if all(p.exists() for p in paths):
        log("  dùng lát cắt đã tạo")
        return paths
    pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "yelpzip" / "reviews.parquet", columns=COLS) \
        .to_parquet(paths[0], index=False)
    log(f"  đọc {raw} (bỏ nhãn và văn bản)")
    z = load_yelpzip_csv(raw)[COLS + ["rating"]].sort_values(["timestamp", "review_id"], kind="mergesort")
    nyc = set(nyc_products(z, xlsx, out_dir))
    is_nyc = z["product_id"].isin(nyc)
    for p, part in zip(paths[1:], (z[~is_nyc], z[is_nyc], z)):
        part[COLS].reset_index(drop=True).to_parquet(p, index=False)
        log(f"  {p.name}: {len(part):,} review")
    return paths


def make_slices(raw: Path, targets: list[int], seed: int, out_dir: Path, how: str) -> list[Path]:
    from drm.raw_loaders import load_yelpzip_csv
    paths = [out_dir / f"slice_{how}_{t if t else 'all'}.parquet" for t in targets]
    if all(p.exists() for p in paths):
        log("  dùng lát cắt đã tạo")
        return paths
    log(f"  đọc {raw} (bỏ nhãn và văn bản)")
    df = load_yelpzip_csv(raw)[COLS].sort_values(["timestamp", "review_id"], kind="mergesort")
    if how == "connected":
        order = connected_order(df)
    else:
        prods = df["product_id"].drop_duplicates().sort_values().to_numpy()
        order = np.random.default_rng(seed).permutation(prods)
    cum = df["product_id"].value_counts().reindex(order).cumsum()
    for t, p in zip(targets, paths):
        k = len(order) if not t else int(np.searchsorted(cum.to_numpy(), t) + 1)
        keep = set(order[:min(k, len(order))])
        df[df["product_id"].isin(keep)].reset_index(drop=True).to_parquet(p, index=False)
        log(f"  {p.name}: {k} sản phẩm")
    return paths


def describe(p: Path, freq: str) -> dict:
    r = pd.read_parquet(p, columns=COLS)
    ts = pd.to_datetime(r["timestamp"])
    uc = r["user_id"].value_counts()
    return {"slice": slice_name(p).removeprefix("slice_"), "rev_per_user": float(uc.mean()),
            "pct_rev_users_ge3": float(uc[uc >= 3].sum() / len(r)),
            "rev_per_product": float(len(r) / r["product_id"].nunique()),
            "n_reviews": len(r), "n_users": r["user_id"].nunique(),
            "n_products": r["product_id"].nunique(), "start": str(ts.min().date()), "end": str(ts.max().date()),
            "n_cutoffs_all": len(make_cutoffs(ts, freq))}


# --------------------------------------------------------------------------- báo cáo
def slope(df: pd.DataFrame) -> float:
    df = df.assign(seconds=np.where(df["status"] == "timeout", df["est_seconds"], df["seconds"]),
                   status=np.where((df["status"] == "timeout") & df["est_seconds"].notna(), "ok", df["status"]))
    ok = df[(df["status"] == "ok") & (df["seconds"] > 0)]
    if len(ok) < 3:
        return np.nan
    return float(np.polyfit(np.log(ok["n_reviews"]), np.log(ok["seconds"]), 1)[0])


def write_report(path: Path, res: pd.DataFrame, info: dict, timeout: int) -> None:
    sl = res.drop_duplicates("slice")
    md = ["# TV2 · GĐ3 — Khả năng mở rộng của khai phá nhóm (B3) và đặc trưng cặp (B2)", "",
          f"- Nguồn: {info['source']}. Lát cắt lồng nhau theo tập sản phẩm, lấy toàn bộ review của các sản phẩm được "
          "chọn. " + {"datasets": "Các lát là bộ dữ liệu thật, mỗi bộ trọn vẹn: bộ 67k của pipeline, YelpZip ngoài "
                                  "NYC, YelpNYC (" + info.get("nyc_note", "") + ") và YelpZip đầy đủ; mật độ đồng "
                                  "đánh giá là mật độ thật của từng bộ.",
                      "connected": "Thứ tự sản phẩm tham lam theo độ kết nối (thuật toán của "
                                   "`scripts/make_sub_from_zip.py`); lát nhỏ thưa hơn dữ liệu thật, chỉ dùng đối chứng.",
                      "random": f"Thứ tự sản phẩm ngẫu nhiên (seed {info['seed']}); lát nhỏ rất thưa, chỉ dùng đối chứng.",
                      "input": "Lát cắt do người chạy cung cấp."}[info["order"]],
          f"- Cấu hình khai phá mặc định: **{info['config']}**, giao dịch `{info['tx']['transaction_mode']}`, tập "
          f"`{info['groups']['itemsets']}`, mốc `{info['freq']}`, giới hạn mỗi mốc {info['groups']['time_budget_s']}s / "
          f"{info['groups']['max_rss_mb']} MB / {info['groups']['max_itemsets']:,} tập đóng.",
          f"- Mỗi bước chạy trong một tiến trình con riêng, giới hạn {timeout}s (riêng weekly {info['weekly_timeout']}s) và trần RAM {info['max_rss_mb']:.0f} MB "
          f"(80% RAM còn trống lúc bắt đầu, trên tổng {info['ram_total_gb']:.1f} GB của máy; {info['cpus']} CPU). Peak "
          "RSS là đỉnh bộ nhớ của tiến trình con đó (gồm cả đọc lát cắt). Các bước chạy tuần tự.",
          "- Không nạp nhãn, không tính metric: đây chỉ là đo tài nguyên.", "",
          "## 1. Lát cắt", "",
          table(pd.DataFrame({"Lát": sl["slice"], "Review": sl["n_reviews"].map(lambda x: f"{x:,}"),
                              "User": sl["n_users"].map(lambda x: f"{x:,}"),
                              "Sản phẩm": sl["n_products"].map(lambda x: f"{x:,}"),
                              "Khoảng thời gian": sl["start"] + " → " + sl["end"],
                              "Review/user": sl["rev_per_user"].map(lambda x: f"{x:.2f}"),
                              "Review của user có ≥3 review": sl["pct_rev_users_ge3"].map(lambda x: f"{100 * x:.1f}%"),
                              "Review/sản phẩm": sl["rev_per_product"].map(lambda x: f"{x:.0f}"),
                              "Số mốc tuần": sl["n_cutoffs_all"]})), "",
           "`Review/user` và tỷ lệ review của user có ≥ 3 review cho biết mật độ: khai phá nhóm chỉ có việc khi user có "
           "nhiều review, nên lát thưa thì chạy nhanh nhưng không phản ánh chi phí thật.", ""]
    md += ["## 2. Thời gian và bộ nhớ", ""]
    for step in STEPS:
        d = res[res["step"] == step]
        if d.empty:
            continue
        cols = {"Lát": d["slice"], "Review": d["n_reviews"].map(lambda x: f"{x:,}"), "Trạng thái": d["status"],
                "Thời gian (s)": d["seconds"].map(lambda x: fmt(x, 1)),
                "Peak RSS (MB)": d["peak_rss_mb"].map(lambda x: fmt(x, 0))}
        if step != "pairs":
            cols["Riêng LCM (s)"] = d["seconds_lcm"].map(lambda x: fmt(x, 1))
            cols["Giao dịch (mốc cuối)"] = d["n_tx"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}")
        if step == "oneshot":
            cols["Nhóm tìm được"] = d["n_groups_found"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}")
            cols["Nhóm giữ lại"] = d["n_groups"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}")
        if step == "weekly":
            cols["Mốc khai phá"] = [("" if pd.isna(n) else f"{int(n)}") if pd.isna(k) else f"{int(k)}/{int(n)}"
                                    for k, n in zip(d["n_cutoffs_done"], d["n_cutoffs"])]
            cols["Ước lượng tổng (s)"] = d["est_seconds"].map(lambda x: "" if pd.isna(x) else f"≈ {x:,.0f}")
            cols["Mốc chạm trần nhóm"] = d["n_cutoffs_capped"].map(lambda x: "" if pd.isna(x) else f"{int(x)}")
            cols["Mốc chậm nhất (s)"] = d["seconds_max_cutoff"].map(lambda x: fmt(x, 2))
            cols["Phiên bản nhóm"] = d["n_versions"].map(lambda x: "" if pd.isna(x) else f"{int(x):,}")
        md += [f"**{STEP_NAMES[step]}**", "", table(pd.DataFrame(cols).reset_index(drop=True)), ""]
        bad = d[d["status"] != "ok"]
        for r in bad.itertuples():
            md += [f"- {r.slice}: **{r.status}** — {r.error}"]
        if len(bad):
            md += [""]

    md += [f"`Nhóm tìm được` là số tập đóng thỏa điều kiện trước khi cắt theo `max_groups` = "
           f"{info['groups']['max_groups']}; `Nhóm giữ lại` là sau khi cắt. LCM vẫn liệt kê đủ mọi tập nên thời gian đo "
           "được không bị trần này làm giảm. `Ước lượng tổng` chỉ có khi bước theo mốc tuần bị dừng vì quá thời gian.", "",
           "## 3. Nhận xét", ""]
    notes = []
    for step in [s for s in STEPS if s in set(res["step"])]:
        d = res[res["step"] == step]
        b = slope(d)
        ok = d[d["status"] == "ok"]
        if ok.empty:
            notes.append(f"**{STEP_NAMES[step]}**: không lát nào chạy xong trong giới hạn.")
            continue
        big = ok.iloc[-1]
        s = (f"**{STEP_NAMES[step]}**: lát lớn nhất chạy xong có {int(big['n_reviews']):,} review, mất "
             f"{big['seconds']:.0f}s, Peak RSS {big['peak_rss_mb']:.0f} MB.")
        if not np.isnan(b):
            kind = "gần tuyến tính" if b < 1.2 else ("trên tuyến tính" if b < 1.8 else "gần bậc hai hoặc hơn")
            s += (f" Hệ số tăng thời gian theo số review (độ dốc log–log) ≈ {b:.2f}, tức {kind}"
                  + (" (có dùng thời gian ước lượng cho lát bị dừng)." if d["est_seconds"].notna().any() else "."))
        est = d[d["est_seconds"].notna()]
        if len(est):
            s += " Ước lượng cho lát chưa chạy xong: " + ", ".join(
                f"{r.slice} ≈ {r.est_seconds / 3600:.1f} giờ" for r in est.itertuples()) + "."
        fail = d[d["status"] != "ok"]
        if len(fail):
            s += " Không chạy xong ở: " + ", ".join(f"{r.slice} ({r.status})" for r in fail.itertuples()) + "."
        notes.append(s)
    w = res[(res["step"] == "weekly") & (res["status"] == "ok")]
    if len(w):
        share = (w["seconds_lcm"] / w["seconds"]).median()
        which = ", ".join(w["slice"])
        notes.append(f"Ở giao thức theo mốc tuần, LCM chỉ chiếm khoảng {share:.0%} thời gian (đo trên lát chạy xong: "
                     f"{which}); "
                     "phần còn lại là dựng lại giao dịch từ đầu ở mỗi mốc. Dựng giao dịch tăng dần (chỉ cập nhật các "
                     "cửa sổ có review mới) là hướng tối ưu rõ nhất nếu cần chạy trên dữ liệu lớn hơn.")
    o = res[(res["step"] == "oneshot") & (res["status"] == "ok")]
    if len(o) and len(w):
        m = o.merge(w, on="slice", suffixes=("_o", "_w"))
        if len(m):
            ratio = (m["seconds_w"] / m["seconds_o"]).median()
            notes.append(f"Giao thức theo mốc tuần tốn khoảng {ratio:.0f} lần một lần khai phá ở mốc cuối (lát "
                         f"{', '.join(m['slice'])}), vì phải khai phá lại ở mọi mốc. Đây là cái giá của việc chống rò rỉ "
                         "theo snapshot; một lần khai phá đơn lẻ thì rẻ ở mọi quy mô đã thử.")
    est = res[(res["step"] == "weekly") & res["est_seconds"].notna()]
    if len(est):
        notes.append("Ước lượng thời gian cho lát bị dừng dựa trên mô hình thời gian mỗi mốc = a + b × số review đã quan "
                     "sát, khớp trên các mốc đã xong. Khi kiểm thử trên lát 67k (dừng sau 60s), ước lượng cao hơn thực đo "
                     "khoảng 25–30%; lát càng chạy được nhiều mốc trước khi dừng thì ước lượng càng sát ("
                     + ", ".join(f"{r.slice}: {int(r.n_cutoffs_done)}/{int(r.n_cutoffs)} mốc" for r in est.itertuples())
                     + "). Thời gian đo cũng dao động theo tải của máy (các ứng dụng khác vẫn chạy), nên chỉ nên đọc "
                     "theo bậc độ lớn.")
    md += [f"{i}. {n}" for i, n in enumerate(notes, 1)] + [""]
    path.write_text("\n".join(md), encoding="utf-8")


# --------------------------------------------------------------------------- chính
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipeline.yaml")
    ap.add_argument("--raw", default="data/raw/Yelp-Dataset/yelpzip.csv")
    ap.add_argument("--targets", type=int, nargs="+", default=[67395, 150000, 359052, 0],
                    help="số review mục tiêu của từng lát; 0 = toàn bộ")
    ap.add_argument("--inputs", nargs="*", help="dùng các lát parquet có sẵn thay vì tự cắt")
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--timeout", type=int, default=1800, help="giới hạn thời gian mỗi bước (giây)")
    ap.add_argument("--weekly-timeout", type=int, default=7200,
                    help="giới hạn cho bước weekly; quá thì ước lượng tổng thời gian từ tiến độ")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--order", choices=("datasets", "connected", "random"), default="datasets")
    ap.add_argument("--nyc-xlsx", default="data/raw/Yelp-Dataset/YelpNYC/Yelp Metadata.xlsx")
    ap.add_argument("--max-rss-mb", type=float, default=None,
                    help="trần RAM mỗi bước; mặc định 80%% RAM còn trống lúc bắt đầu (tối thiểu 1500)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--_step", help=argparse.SUPPRESS)
    ap.add_argument("--_slice", help=argparse.SUPPRESS)
    ap.add_argument("--_out", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._step:
        step_child(a.pipeline, a._step, a._slice, a._out)
        return

    keep_awake()
    cfg = load_cfg(a.pipeline)
    out_dir = PROJECT_ROOT / "outputs" / "tv2_stage3" / "scale"
    out_dir.mkdir(parents=True, exist_ok=True)
    log("1/3 chuẩn bị lát cắt")
    if a.inputs:
        paths, source = [Path(p).resolve() for p in a.inputs], "lát cắt có sẵn: " + ", ".join(a.inputs)
    else:
        raw = PROJECT_ROOT / a.raw
        if a.order == "datasets":
            paths = dataset_slices(raw, PROJECT_ROOT / a.nyc_xlsx, out_dir)
        else:
            paths = make_slices(raw, a.targets, a.seed, out_dir, a.order)
        source = f"`{a.raw}` (YelpZip đầy đủ)"
    desc = [describe(p, cfg["snapshot_freq"]) for p in paths]
    order = np.argsort([d["n_reviews"] for d in desc])
    paths, desc = [paths[i] for i in order], [desc[i] for i in order]

    import psutil
    vm = psutil.virtual_memory()
    max_rss = a.max_rss_mb or max(1500.0, 0.8 * vm.available / 2 ** 20)
    log(f"2/3 đo từng bước (mỗi bước một tiến trình con, trần RAM {max_rss:.0f} MB)")
    rows, given_up = [], {}
    for p, d in zip(paths, desc):
        log(f"  {slice_name(p)}: {d['n_reviews']:,} review, {d['n_products']:,} sản phẩm")
        for step in a.steps:
            if step in given_up:
                res = {"step": step, "status": "skipped", "error": f"đã {given_up[step]} ở lát nhỏ hơn"}
                log(f"    {step}: bỏ qua ({res['error']})")
            else:
                res = run_step(a.pipeline, step, p, out_dir, a.weekly_timeout if step == "weekly" else a.timeout,
                               a.force, max_rss)
                if res["status"] in ("failed", "error", "oom") or (res["status"] == "timeout" and step != "weekly"):
                    given_up[step] = {"timeout": "quá thời gian", "failed": "vượt giới hạn khai phá",
                                      "error": "lỗi", "oom": "vượt trần RAM"}[res["status"]]
            rows.append({**d, **res})
    res = pd.DataFrame(rows)
    for c in ("seconds", "peak_rss_mb", "seconds_lcm", "n_tx", "n_groups", "n_groups_found", "n_cutoffs",
              "seconds_max_cutoff", "n_versions", "n_cutoffs_capped", "n_cutoffs_done", "est_seconds", "error"):
        if c not in res:
            res[c] = np.nan
    res.to_csv(out_dir / "scale.csv", index=False)

    log("3/3 báo cáo")
    c = {k: base_tx(cfg)[k] for k in TX_KEYS}
    info = {"weekly_timeout": a.weekly_timeout, "source": source, "seed": a.seed, "order": a.order if not a.inputs else "input", "config": label(c), "tx": base_tx(cfg), "groups": cfg["stages"]["groups"],
            "freq": cfg["snapshot_freq"], "max_rss_mb": max_rss, "ram_total_gb": vm.total / 2 ** 30,
            "cpus": psutil.cpu_count()}
    nj = out_dir / "nyc_products.json"
    if nj.exists() and info["order"] == "datasets":
        n = json.loads(nj.read_text(encoding="utf-8"))
        info["nyc_note"] = (f"ghép được {len(n['product_ids'])}/{n['n_nyc']} nhà hàng, {n['n_exact']} khớp chính xác "
                            f"theo ngày + số sao, {n['n_fuzzy']} khớp >= 90%")
    rep = PROJECT_ROOT / "reports" / "tv2_stage3_scale.md"
    write_report(rep, res, info, a.timeout)
    log(f"ghi {rep} và {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
