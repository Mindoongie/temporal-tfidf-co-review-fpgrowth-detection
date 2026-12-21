"""P5: chạy python scripts/evaluate_group_recovery.py --dataset yelpnyc
để bơm trên Validation và đánh giá nhiều seed. Dùng --run-dir cho artifact cũ.

Script này đọc artifact của một lần bơm nhóm giả lập, quét nhiều
ngưỡng τ trên **Validation**, chọn ngưỡng theo tiêu chí đã định trước, rồi báo
cáo tách biệt:

* **Candidate Recall** — tỷ lệ nhóm bơm có candidate Jaccard ≥ τ (ghép 1–1).
* **Top-K Recovery** — theo support của FP-Growth và theo điểm nghi ngờ của mô hình M5.
* **Precision/Recall thành viên** — micro, macro trên mọi ground-truth group,
  và trung bình trên các cặp đã ghép.
* **Control** — số nhóm đợt tăng hợp lệ bị gắn candidate (false alarm tầng nhóm).

Không chấm Test. Không tính lại đặc trưng; chỉ đọc artifact nên chạy rất nhanh.

Ví dụ:
    python scripts/evaluate_group_recovery.py --run-dir outputs/synthetic/yelpnyc
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.eval.synthetic_injection import (  # noqa: E402
    group_recovery_curve,
    match_groups,
    select_tau,
    top_k_recovery,
    top_k_recovery_by_score,
)


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _naive_ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize(None) if ts.tzinfo else ts


def _json_default(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _load_run_summary(run_dir: Path) -> dict:
    path = run_dir / "run_summary.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Cần artifact của một lần bơm nhóm giả lập."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _load_ground_truth(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    gt_dir = run_dir / "ground_truth"
    groups_path = gt_dir / "groups.csv"
    members_path = gt_dir / "group_members.csv"
    if not groups_path.exists() or not members_path.exists():
        raise FileNotFoundError(
            f"Thiếu ground truth trong {gt_dir}. Cần artifact của một lần bơm nhóm giả lập."
        )
    groups = pd.read_csv(groups_path)
    members = pd.read_csv(members_path)
    return groups, members


def _candidates_from_features(run_dir: Path) -> list[dict]:
    """Fallback: dựng lại candidate mới nhất từ bảng feature."""
    feat = run_dir / "features"
    gpath = feat / "groups.parquet"
    mpath = feat / "group_members.parquet"
    ppath = feat / "group_products.parquet"
    if not (gpath.exists() and mpath.exists() and ppath.exists()):
        raise FileNotFoundError(
            "Không thấy group_candidates.json lẫn features/groups*.parquet. "
            "Cần artifact của một lần bơm nhóm giả lập."
        )
    groups = pd.read_parquet(gpath)
    members = pd.read_parquet(mpath)
    products = pd.read_parquet(ppath)
    user_by_version = members.groupby("group_id")["user_id"].apply(lambda s: set(map(str, s)))
    prod_by_version = products.groupby("group_id")["product_id"].apply(lambda s: set(map(str, s)))

    latest: dict[str, dict] = {}
    for row in groups.itertuples(index=False):
        version_id = str(row.group_id)
        base_id = version_id.split("@", 1)[0]
        ps = prod_by_version.get(version_id, set())
        us = user_by_version.get(version_id, set())
        if not ps or not us:
            continue
        mined = str(row.snapshot_id)
        if len(mined) == 10:
            mined = mined + "T00:00:00Z"
        previous = latest.get(base_id)
        mined_ts = _naive_ts(mined)
        if previous is None or mined_ts > _naive_ts(previous["mined_through"]):
            latest[base_id] = {
                "group_id": base_id,
                "user_ids": sorted(us),
                "product_ids": sorted(ps),
                "support": int(getattr(row, "support", 0)),
                "mined_through": mined_ts,
            }
    return list(latest.values())


def _load_candidates(run_dir: Path) -> list[dict]:
    path = run_dir / "group_candidates.json"
    if not path.exists():
        print(f"  [!] Không thấy {path.name}; dựng lại từ features/groups*.parquet.")
        return _candidates_from_features(run_dir)
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates", payload) if isinstance(payload, dict) else payload
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"{path} không chứa danh sách candidate hợp lệ.")
    out = []
    for c in candidates:
        out.append({
            "group_id": str(c["group_id"]),
            "user_ids": set(map(str, c["user_ids"])),
            "product_ids": set(map(str, c["product_ids"])),
            "support": int(c.get("support", 0)),
            "mined_through": _naive_ts(c["mined_through"]),
        })
    return out


def _pick_score_column(scores: pd.DataFrame, summary: dict, requested: str | None) -> str | None:
    candidates = [c for c in scores.columns if c.startswith("score_M5_")]
    if requested:
        if requested not in scores.columns:
            raise ValueError(f"Không thấy cột điểm {requested!r} trong scores_val.csv.")
        return requested
    if not candidates:
        return None
    synthetic = summary.get("synthetic_metrics", {})

    def ap_for(col: str) -> float:
        key = col[len("score_"):]
        return float(synthetic.get(key, {}).get("average_precision") or -1.0)

    return max(candidates, key=ap_for)


def _candidate_scores(
    scores: pd.DataFrame,
    candidates: list[dict],
    score_col: str,
) -> dict[str, float]:
    """Điểm nghi ngờ của candidate = max xác suất M5 trên review sau mốc khai phá."""
    ts = pd.to_datetime(scores["timestamp"])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    users = scores["user_id"].astype(str)
    products = scores["product_id"].astype(str)
    values = pd.to_numeric(scores[score_col], errors="coerce")
    out: dict[str, float] = {}
    for c in candidates:
        mined = _naive_ts(c["mined_through"])
        mask = (
            users.isin(c["user_ids"])
            & products.isin(c["product_ids"])
            & (ts > mined)
        )
        vals = values[mask]
        out[str(c["group_id"])] = float(vals.max()) if len(vals) else 0.0
    return out


def _per_kind(
    groups: pd.DataFrame,
    members: pd.DataFrame,
    candidates: list[dict],
    tau: float,
) -> dict[str, dict]:
    out = {}
    for kind in ("synthetic_attack", "synthetic_promotion", "synthetic_control"):
        subset = groups[groups["method"] == kind]
        if subset.empty:
            continue
        rec = match_groups(subset, members, candidates, tau=tau)
        out[kind] = {k: v for k, v in rec.items() if k != "matches"}
    return out


def _top_k_table(
    groups: pd.DataFrame,
    members: pd.DataFrame,
    candidates: list[dict],
    k_values: list[int],
    tau: float,
    scores: dict[str, float] | None,
) -> dict:
    out = {"support": top_k_recovery(groups, members, candidates, k_values=k_values, tau=tau)}
    if scores is not None:
        out["model_score"] = top_k_recovery_by_score(
            groups, members, candidates, scores, k_values=k_values, tau=tau
        )
    return out


def _write_report(path: Path, summary: dict) -> None:
    curve = pd.DataFrame(summary["tau_curve"])
    sel = summary["selection"]
    rec = summary["recovery_at_selected_tau"]
    lines = [
        "# P5: chốt τ & đánh giá Synthetic Injection trên Validation",
        "",
        f"- Nguồn chạy: `{summary['run_dir']}`",
        f"- Dataset: `{summary.get('dataset', '?')}`",
        f"- Seed injection: `{summary.get('injection_seed', '?')}`",
        f"- Review bơm: **{summary.get('n_injected', 0):,}** "
        f"({summary.get('n_collusion_groups', 0)} nhóm cấu kết, "
        f"{summary.get('n_control_groups', 0)} nhóm đối chứng)",
        f"- Candidate FP-Growth: **{summary['n_candidates']:,}**",
        f"- Ground-truth cấu kết: **{summary['n_gt_collusion']}**",
        "",
        "## 1. Chốt ngưỡng τ trên Validation",
        "",
        f"- Tiêu chí: tối đa `{sel['metric']}` với `Candidate Recall >= "
        f"{sel['min_candidate_recall']:.2f}`.",
        f"- **τ chốt = {sel['tau']:.2f}** (metric = {sel['metric_value']:.4f}, "
        f"Candidate Recall = {sel['candidate_recall']:.4f}).",
        f"- Ràng buộc đạt: **{'có' if sel['feasible'] else 'không'}**"
        f"{' — đã fallback toàn bộ lưới' if not sel['feasible'] else ''}.",
        "",
        "Đọc kèm bảng: τ càng cao thì Candidate Recall và member recall càng giảm; các candidate",
        "FP-Growth thường là **tập con** của nhóm bơm do mỗi thành viên chỉ tham gia một phần sản phẩm.",
        "Vì vậy member precision = 1,0 nhưng member recall thấp hơn nhiều.",
        "",
        "| τ | Candidate Recall | Candidate Precision | Member micro P | Member micro R | Member micro F1 | Control bị gắn |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in curve.itertuples(index=False):
        control = f"{getattr(row, 'control_matched', 0)}/{getattr(row, 'control_n', 0)}"
        lines.append(
            f"| {row.tau:.2f} | {row.candidate_recall:.4f} | {row.candidate_precision:.4f} | "
            f"{row.micro_member_precision:.4f} | {row.micro_member_recall:.4f} | "
            f"{row.micro_member_f1:.4f} | {control} |"
        )
    lines += [
        "",
        "## 2. Review-level (từ lần bơm giả lập)",
        "",
        "| Mức | Mixed AP | Synthetic-only AP | Recall@threshold-mixed |",
        "|---|---:|---:|---:|",
    ]
    mixed = summary.get("review_level", {}).get("mixed", {})
    syn = summary.get("review_level", {}).get("synthetic", {})
    for name in sorted(syn):
        m = mixed.get(name, {})
        s = syn.get(name, {})
        lines.append(
            f"| {name} | {m.get('average_precision', float('nan')):.4f} | "
            f"{s.get('average_precision', float('nan')):.4f} | "
            f"{s.get('recall_at_mixed_threshold', float('nan')):.4f} |"
        )
    lines += [
        "",
        "## 3. Kết quả tại τ đã chốt",
        "",
        f"- Candidate Recall: **{rec['candidate_recall']:.4f}** "
        f"({rec['n_matched']}/{rec['n_gt']} nhóm)",
        f"- Candidate Precision: **{rec['candidate_precision']:.4f}** "
        f"({rec['n_matched']}/{rec['n_candidates']} candidate)",
        f"- Member micro P / R / F1: **{rec['micro_member_precision']:.4f} / "
        f"{rec['micro_member_recall']:.4f} / {rec['micro_member_f1']:.4f}**",
        f"- Member macro (mọi GT) P / R / F1: **{rec['macro_member_precision_all']:.4f} / "
        f"{rec['macro_member_recall_all']:.4f} / {rec['macro_member_f1_all']:.4f}**",
        f"- Member P / R trung bình trên cặp đã ghép: **{rec['mean_member_precision']:.4f} / "
        f"{rec['mean_member_recall']:.4f}**",
        f"- Jaccard trung bình của cặp đã ghép: **{rec['mean_jaccard']:.4f}**",
        f"- Control bị gắn candidate: **{rec['control']['n_matched']}/{rec['control']['n_gt']}**",
        "",
        "### Top-K Recovery",
        "",
        "| K | Theo support | Theo điểm M5 |",
        "|---:|---:|---:|",
    ]
    topk = summary["top_k"]
    for k in summary["top_k_values"]:
        sup = topk["support"].get(f"top_{k}", 0.0)
        mod = topk.get("model_score", {}).get(f"top_{k}")
        mod_s = f"{mod:.4f}" if mod is not None else "—"
        lines.append(f"| {k} | {sup:.4f} | {mod_s} |")
    lines += [
        "",
        "### Tách theo loại nhóm",
        "",
        "| Loại | GT | Khớp | Candidate Recall | Member micro P / R / F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, m in summary["per_kind"].items():
        lines.append(
            f"| {kind} | {m['n_gt']} | {m['n_matched']} | {m['candidate_recall']:.4f} | "
            f"{m['micro_member_precision']:.4f} / {m['micro_member_recall']:.4f} / "
            f"{m['micro_member_f1']:.4f} |"
        )
    lines += [
        "",
        "## 4. Ghi chú & giới hạn",
        "",
        "- Chỉ dùng **Validation**; Test cuối vẫn giữ nguyên cho bước 6.",
        "- Ghép 1–1 bằng Hungarian assignment, nên một candidate không được tính cho hai nhóm bơm.",
        "- Candidate Precision thấp là bản chất của tập FP-Growth rộng; Candidate Recall và",
        "  chất lượng thành viên mới là chỉ số chính khi phục hồi nhóm.",
        "- `Top-K theo điểm M5` xếp hạng candidate bằng max xác suất của mô hình trên các review",
        "  thuộc nhóm sau mốc khai phá; đây là đánh giá xếp hạng, không thay đổi tập candidate.",
        "- Kết quả phụ thuộc một seed injection trên Validation; cần chạy thêm nhiều seed và báo cáo",
        "  trên seed khác với seed dùng để chọn τ.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args) -> dict:
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = _load_run_summary(run_dir)
    groups, members = _load_ground_truth(run_dir)
    candidates = _load_candidates(run_dir)
    collusion = groups[groups["method"].isin(["synthetic_attack", "synthetic_promotion"])]
    control = groups[groups["method"] == "synthetic_control"]
    if collusion.empty:
        raise ValueError("Ground truth không có nhóm cấu kết (attack/promotion).")

    syn_cfg = _load_yaml(args.synthetic_config)
    eval_cfg = syn_cfg.get("evaluation", {})
    taus = args.taus or eval_cfg.get("tau_grid", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    taus = sorted({float(t) for t in taus})
    top_k_values = args.top_k or eval_cfg.get("top_k", [10, 20, 50])
    top_k_values = sorted({int(k) for k in top_k_values})
    selection_cfg = eval_cfg.get("tau_selection", {})
    min_recall = (args.min_candidate_recall if args.min_candidate_recall is not None
                  else float(selection_cfg.get("min_candidate_recall", 0.5)))
    metric = args.metric or selection_cfg.get("metric", "micro_member_f1")

    scores = None
    score_col = None
    score_path = run_dir / "scores_val.csv"
    if score_path.exists():
        scores = pd.read_csv(score_path)
        score_col = _pick_score_column(scores, summary, args.score_column)
    candidate_scores = _candidate_scores(scores, candidates, score_col) if score_col else None

    print("=" * 78)
    print("  P5 — CHỐT τ & ĐÁNH GIÁ PHỤC HỒI NHÓM SYNTHETIC")
    print("=" * 78)
    print(f"  Run dir       : {run_dir}")
    print(f"  Candidates    : {len(candidates):,} | GT cấu kết: {len(collusion)} "
          f"| Control: {len(control)}")
    print(f"  τ grid        : {taus[0]:.2f} → {taus[-1]:.2f} ({len(taus)} mức)")
    print(f"  Tiêu chí      : max {metric}, Candidate Recall >= {min_recall:.2f}")
    if score_col:
        print(f"  Điểm xếp hạng : {score_col}")

    curve = group_recovery_curve(
        collusion, members, candidates, taus, control_groups=control
    )
    selection = select_tau(curve, min_candidate_recall=min_recall, metric=metric)
    tau = selection["tau"]
    recovery = match_groups(collusion, members, candidates, tau=tau)
    recovery["control"] = match_groups(control, members, candidates, tau=tau)
    recovery["top_k"] = _top_k_table(
        collusion, members, candidates, top_k_values, tau, candidate_scores
    )
    recovery["per_kind"] = _per_kind(groups, members, candidates, tau)
    recovery["score_column"] = score_col

    # Bảng τ gọn để đọc nhanh trên terminal.
    show_cols = ["tau", "candidate_recall", "candidate_precision",
                 "micro_member_precision", "micro_member_recall", "micro_member_f1"]
    if "control_matched" in curve.columns:
        show_cols += ["control_matched", "control_n"]
    print("\n" + curve[show_cols].round(4).to_string(index=False))

    print(f"\n  → τ chốt = {tau:.2f} | Candidate Recall = {recovery['candidate_recall']:.4f} "
          f"| Member micro F1 = {recovery['micro_member_f1']:.4f}")
    print(f"  → Member micro P/R = {recovery['micro_member_precision']:.4f} / "
          f"{recovery['micro_member_recall']:.4f}")
    print(f"  → Top-K support: " + ", ".join(
        f"{k}={v:.3f}" for k, v in recovery["top_k"]["support"].items()))
    if "model_score" in recovery["top_k"]:
        print(f"  → Top-K model  : " + ", ".join(
            f"{k}={v:.3f}" for k, v in recovery["top_k"]["model_score"].items()))
    print(f"  → Control bị gắn: {recovery['control']['n_matched']}/{recovery['control']['n_gt']}")

    curve.to_csv(out_dir / "tau_curve.csv", index=False)
    summary_out = {
        "run_dir": str(run_dir),
        "dataset": summary.get("dataset"),
        "injection_seed": summary.get("seed"),
        "n_injected": summary.get("injection", {}).get("n_injected"),
        "n_collusion_groups": summary.get("injection", {}).get("n_collusion_groups"),
        "n_control_groups": summary.get("injection", {}).get("n_control_groups"),
        "n_candidates": len(candidates),
        "n_gt_collusion": int(len(collusion)),
        "tau_grid": taus,
        "selection": selection,
        "tau_curve": curve.to_dict(orient="records"),
        "recovery_at_selected_tau": recovery,
        "top_k_values": top_k_values,
        "top_k": recovery["top_k"],
        "per_kind": recovery["per_kind"],
        "score_column": score_col,
        "review_level": {
            "mixed": summary.get("mixed_metrics", {}),
            "synthetic": summary.get("synthetic_metrics", {}),
        },
    }
    _write_json(out_dir / "group_recovery_summary.json", summary_out)
    _write_json(out_dir / "group_recovery.json", recovery)
    _write_report(out_dir / "group_recovery_report.md", summary_out)
    print(f"\n  Đã lưu → {out_dir / 'group_recovery_summary.json'}")
    print(f"  Báo cáo → {out_dir / 'group_recovery_report.md'}")
    return summary_out


def main():
    ap = argparse.ArgumentParser(description="P5: chốt τ & đánh giá phục hồi nhóm")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=["yelpnyc", "yelpnyc_dev"])
    source.add_argument("--run-dir",
                    help="thư mục artifact của lần bơm giả lập")
    ap.add_argument("--workers", type=int, default=1, help="số seed chạy cùng lúc khi dùng --dataset")
    ap.add_argument("--output-dir", default=None,
                    help="thư mục ghi kết quả (mặc định trùng run-dir)")
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    ap.add_argument("--taus", type=float, nargs="+", default=None,
                    help="danh sách ngưỡng τ, ví dụ: --taus 0.3 0.4 0.5 0.6")
    ap.add_argument("--top-k", type=int, nargs="+", default=None)
    ap.add_argument("--min-candidate-recall", type=float, default=None)
    ap.add_argument("--metric", default=None,
                    help="cột metric dùng chọn τ (mặc định micro_member_f1)")
    ap.add_argument("--score-column", default=None,
                    help="cột score trong scores_val.csv (mặc định tự chọn M5 tốt nhất)")
    args = ap.parse_args()
    if args.dataset:
        from src.eval.graph_recovery import run_experiment
        if any([args.taus, args.top_k, args.min_candidate_recall is not None, args.metric, args.score_column]):
            ap.error("Khi chạy --dataset, đặt tham số trong --synthetic-config")
        output = Path(args.output_dir or ROOT / "outputs" / "graph_recovery" / args.dataset)
        return run_experiment(args.dataset, _load_yaml(args.synthetic_config), output, args.workers)
    args.run_dir = args.run_dir or "outputs/synthetic/yelpnyc"
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    return run(args)


if __name__ == "__main__":
    main()
