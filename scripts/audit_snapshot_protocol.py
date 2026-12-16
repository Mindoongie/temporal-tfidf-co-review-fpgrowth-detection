"""TV1 · GĐ3 — rà soát giao thức snapshot trên từng lát dữ liệu.

    python scripts/audit_snapshot_protocol.py                       # mọi lát có trong data/interim
    python scripts/audit_snapshot_protocol.py --datasets yelpzip --invariance-cutoffs 8
    python scripts/audit_snapshot_protocol.py --skip-invariance     # chỉ các kiểm tra rẻ

Kiểm tra rẻ (mọi lát): timestamp chỉ có ngày, bảng snapshot, mốc quyết định T_k của TV1/TV3/TV4/TV5 trùng nhau,
ranh giới Train/Val/Test của TV5 nằm giữa hai lô, mined_through của nhóm nằm trên lưới mốc (nếu đã có bảng nhóm).
Kiểm tra đắt (một lát, mặc định yelpzip): bất biến tương lai của pairs / group (+GCS) / temporal tại nhiều mốc trải
đều dòng thời gian, dùng đúng hàm kiểm của pipeline. Không đọc nhãn trong các stage; Test không bị chấm.
Ghi reports/tv1_stage3_protocol_audit.md và outputs/tv1_stage3/protocol_audit.json.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import yaml

from drm.config import PROJECT_ROOT, resolve, set_seed
from drm.io import read_table
from drm.pipeline import compute_features, load_reviews, run_leakchecks
from drm.protocol_audit import (audit_date_only, audit_decision_points, audit_group_versions,
                                audit_snapshot_table, audit_split, invariance_cutoffs, time_of_day_demo)
from drm.repro import config_consistency
from drm.slices import SLICE_ORDER


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ok(b):
    return "OK" if b else "**LỖI**"


def stored_versions(cfg, ds):
    """mined_through của phiên bản nhóm từ lần chạy pipeline gần nhất (nếu có)."""
    p = resolve(cfg["output_dir"]) / ds / "features" / "groups.parquet"
    if not p.exists():
        return None
    g = pd.read_parquet(p, columns=["snapshot_id"])
    return [{"mined_through": f"{s}T00:00:00Z"} for s in g["snapshot_id"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--invariance-dataset", default="yelpzip")
    ap.add_argument("--invariance-cutoffs", type=int, default=6)
    ap.add_argument("--skip-invariance", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(resolve(a.config), encoding="utf-8"))
    set_seed(cfg["seed"])
    freq = cfg["snapshot_freq"]
    interim = resolve(cfg["data"]["interim_dir"])
    datasets = a.datasets or [d for d in SLICE_ORDER if (interim / d / "reviews.parquet").exists()]
    out_dir = resolve("outputs/tv1_stage3")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"freq": freq, "config_consistency": config_consistency(cfg), "datasets": {}}

    for ds in datasets:
        log(f"[{ds}] kiểm tra rẻ")
        r = read_table(interim / ds, "reviews").sort_values(["timestamp", "review_id"], kind="mergesort") \
            .reset_index(drop=True)
        snaps = read_table(interim / ds, "snapshots") if (interim / ds / "snapshots.parquet").exists() else None
        vs = stored_versions(cfg, ds)
        res = {"n_reviews": len(r),
               "date_only": audit_date_only(r),
               "snapshot_table": audit_snapshot_table(r, snaps, freq),
               "decision_points": audit_decision_points(r, freq),
               "split": audit_split(r, cfg),
               "group_versions": audit_group_versions(r, vs, freq) if vs else None}
        result["datasets"][ds] = res
        log(f"  " + ", ".join(f"{k}={ok(v['ok'])}" for k, v in res.items() if isinstance(v, dict) and "ok" in v))

    inv = None
    if not a.skip_invariance and a.invariance_dataset in datasets:
        ds = a.invariance_dataset
        log(f"[{ds}] bất biến tương lai tại {a.invariance_cutoffs} mốc")
        c = copy.deepcopy(cfg)
        c["data"]["dataset"] = ds
        c["cache"] = True
        reviews = load_reviews(c)
        split = result["datasets"][ds]["split"]
        t = time.time()
        tables, versions, _ = compute_features(reviews, c, resolve(c["output_dir"]) / ds)
        t_feat = round(time.time() - t, 1)
        result["datasets"][ds]["group_versions"] = audit_group_versions(reviews, versions, freq)
        cuts = invariance_cutoffs(reviews, a.invariance_cutoffs, freq,
                                  exclude=[split["train_end"], split["val_end"]])
        c["leakcheck"]["cutoffs"] = [str(x.date()) for x in cuts]
        c["leakcheck"]["future_invariance"] = True
        t = time.time()
        try:
            rep = run_leakchecks(reviews, tables, versions, c, split_info=None)
            inv = {"ok": True, "dataset": ds, "cutoffs": c["leakcheck"]["cutoffs"],
                   "checks": rep["future_invariance"], "structure": rep["structure"],
                   "groups_checked": rep["groups_checked"], "error": None}
        except AssertionError as e:          # LeakageError
            inv = {"ok": False, "dataset": ds, "cutoffs": c["leakcheck"]["cutoffs"], "checks": [], "error": str(e)}
        inv["seconds"] = round(time.time() - t, 1)
        inv["seconds_features"] = t_feat
        log(f"  {ok(inv['ok'])} trong {inv['seconds']}s")
    result["invariance"] = inv

    demo = time_of_day_demo(freq)
    (out_dir / "protocol_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                                 encoding="utf-8")
    write_report(result, demo, PROJECT_ROOT / "reports" / "tv1_stage3_protocol_audit.md")


def write_report(res, demo, path: Path):
    md = ["# TV1 · GĐ3 — Rà soát giao thức snapshot trên từng lát dữ liệu", "",
          "Tạo bằng `python scripts/audit_snapshot_protocol.py`. Lát dữ liệu: "
          "[`tv1_stage3_slices.md`](tv1_stage3_slices.md). Giao thức: [`docs/snapshot.md`](../docs/snapshot.md); "
          "mô tả các phép kiểm: [`docs/tv1_giai_doan_3.md`](../docs/tv1_giai_doan_3.md).", "",
          "## 1. Cấu hình của nhóm", "",
          "| Khóa | Đồng nhất | Giá trị |", "|---|---|---|"]
    for k, v in res["config_consistency"].items():
        vals = sorted({json.dumps(x["value"], ensure_ascii=False) for x in v["values"]})
        md.append(f"| `{k}` | {ok(v['consistent'])} ({len(v['values'])} vị trí) | {' / '.join(vals)} |")
    md += ["", "Vị trí được đối chiếu: `configs/pipeline.yaml`, `configs/default.yaml`, `config/config.yaml`, "
           "`config/config_yelpzip.yaml`, `configs/text_stage3.json` (xem `drm.repro.CONFIG_KEYS`).", "",
           "## 2. Kiểm tra trên từng lát", "",
           "| Lát | Review | Chỉ có ngày | Bảng snapshot | Mốc T_k TV1 = TV3 = TV4 = TV5 | Split giữa hai lô | "
           "mined_through trên lưới |", "|---|---|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        dp = r["decision_points"]
        gv = r["group_versions"]
        md.append(f"| `{ds}` | {r['n_reviews']:,} | {ok(r['date_only']['ok'])} | "
                  f"{ok(r['snapshot_table']['ok'])} ({r['snapshot_table']['n_snapshots']} mốc) | "
                  f"{ok(dp['ok'])} (lệch {sum(dp['mismatch_vs_TV1'].values())}) | {ok(r['split']['ok'])} | "
                  + (f"{ok(gv['ok'])} ({gv['n_versions']} phiên bản)" if gv else "chưa chạy khai phá") + " |")
    md += ["", "Ranh giới Train/Val/Test (TV5, `align_boundary`) trên từng lát:", "",
           "| Lát | Train | Val | Test | Hết Train | Đầu Val | Hết Val | Đầu Test |", "|---|---|---|---|---|---|---|---|"]
    for ds, r in res["datasets"].items():
        s = r["split"]
        md.append(f"| `{ds}` | {s['n']['train']:,} ({s['ratio']['train']:.1%}) | {s['n']['val']:,} "
                  f"({s['ratio']['val']:.1%}) | {s['n']['test']:,} ({s['ratio']['test']:.1%}) | {s['train_end']} | "
                  f"{s['val_start']} | {s['val_end']} | {s['test_start']} |")
    issues = [(ds, k, v) for ds, r in res["datasets"].items() for k, v in r.items()
              if isinstance(v, dict) and v.get("issues")]
    if issues:
        md += ["", "Vấn đề phát hiện:", ""] + [f"- `{ds}` · {k}: {'; '.join(v['issues'])}" for ds, k, v in issues]

    inv = res["invariance"]
    md += ["", "## 3. Bất biến tương lai tại nhiều mốc", ""]
    if inv is None:
        md.append("Không chạy (`--skip-invariance`).")
    else:
        md += [f"Lát `{inv['dataset']}`. Pipeline mặc định chỉ kiểm 2 mốc (hết Train, hết Val); ở đây chạy lại các "
               f"stage trên dữ liệu cắt cụt tại {len(inv['cutoffs'])} mốc snapshot khác, trải đều theo số review: "
               f"{', '.join(inv['cutoffs'])}. Đặc trưng của mọi review có timestamp ≤ mốc phải giữ nguyên.", ""]
        if inv["ok"]:
            md += ["| Stage | Mốc | Review kiểm | Cột kiểm |", "|---|---|---|---|"]
            md += [f"| {x['stage']} | {x['cutoff']} | {x['reviews_checked']:,} | {x['columns_checked']} |"
                   for x in inv["checks"]]
            md += ["", f"Kết quả: **không stage nào đổi đặc trưng khi bỏ dữ liệu tương lai** "
                   f"({len(inv['checks'])} phép kiểm, {inv['seconds']:.0f}s; cấu trúc bảng và "
                   f"{inv['groups_checked']} phiên bản nhóm cũng đạt)."]
        else:
            md.append(f"**LỖI:** {inv['error']}")

    md += ["", "## 4. Rủi ro: dữ liệu có giờ trong ngày", "",
           "Mỗi module biểu diễn mốc quyết định T_k theo cách riêng. Với Yelp (chỉ có ngày) chúng trùng nhau trên mọi "
           "lát (mục 2). Nếu dữ liệu có giờ trong ngày, một review lúc 15:00 Chủ nhật bị xếp khác lô:", "",
           "| timestamp | " + " | ".join(demo.columns[1:]) + " |", "|---" * len(demo.columns) + "|"]
    for _, row in demo.iterrows():
        md.append(f"| {row['timestamp']} | " + " | ".join(str(row[c]) for c in demo.columns[1:]) + " |")
    md += ["", "TV1 xếp review 15:00 vào lô tuần sau, TV4/TV5 vào lô tuần này, còn TV3 đặt mốc quyết định *trước* "
           "chính review đó. Vì vậy pipeline nay dừng ngay khi gặp timestamp có giờ "
           "(`drm.snapshot.assert_date_only`); muốn dùng bộ dữ liệu có giờ thì phải thống nhất lại một cách biểu "
           "diễn T_k cho cả nhóm trước.", ""]
    path.write_text("\n".join(md), encoding="utf-8")
    log(f"báo cáo: {path}")


if __name__ == "__main__":
    main()
