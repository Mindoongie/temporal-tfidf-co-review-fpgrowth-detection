"""TV5 (Chi) — B4 tùy chọn: Isolation Forest / LOF ``novelty=True`` trên Validation.

Đọc artifact GĐ2 (đặc trưng B2/B3 + ``scores_val.csv``), fit bộ dò bất thường trên
**Train không nhãn**, chấm điểm Validation rồi so sánh với B0–B3:

* Review-level mixed: nhãn proxy Yelp + synthetic.
* Synthetic-only: cấu kết = 1; review nền + control = 0.
* Điểm trung bình theo loại nhóm (attack/promotion/control/nền).

Không chấm Test, không dùng nhãn khi fit, không thay đổi τ đã chốt ở GĐ3.

Ví dụ:
    python scripts/run_tv5_b4.py --run-dir outputs/synthetic/yelpzip
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.metrics import compute_all_metrics  # noqa: E402
from src.models.novelty import (  # noqa: E402
    DEFAULT_PREFIXES,
    select_feature_columns,
    score_novelty,
    train_novelty_detector,
)


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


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


def _load_features(features_dir: Path) -> pd.DataFrame:
    """Gộp các bảng ``features_*.parquet`` theo ``review_id`` (1–1)."""
    files = sorted(features_dir.glob("features_*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"Không thấy features_*.parquet trong {features_dir}. "
            "Hãy chạy scripts/run_synthetic_eval.py trước."
        )
    base: pd.DataFrame | None = None
    for path in files:
        df = pd.read_parquet(path)
        if "review_id" not in df.columns:
            raise ValueError(f"{path.name} thiếu cột review_id.")
        df = df.drop(columns=[c for c in ("snapshot_id",) if c in df.columns])
        if df["review_id"].duplicated().any():
            raise ValueError(f"{path.name} có review_id trùng lặp.")
        if base is None:
            base = df
            continue
        overlap = [c for c in df.columns if c in base.columns and c != "review_id"]
        if overlap:
            raise ValueError(
                f"Cột đặc trưng trùng giữa các bảng {path.name}: {overlap[:10]}"
            )
        base = base.merge(df, on="review_id", how="outer", validate="one_to_one")
    assert base is not None
    return base


def _load_scores(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "scores_val.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy chạy scripts/run_synthetic_eval.py trước."
        )
    scores = pd.read_csv(path)
    for col in ("review_id", "label", "is_collusion", "is_synthetic"):
        if col not in scores.columns:
            raise ValueError(f"scores_val.csv thiếu cột {col!r}.")
    if scores["review_id"].duplicated().any():
        raise ValueError("scores_val.csv có review_id trùng lặp.")
    return scores


def _per_kind_mean_score(scores: pd.DataFrame, anomaly: np.ndarray) -> dict[str, float]:
    """Điểm bất thường trung bình theo loại review (cao hơn = đáng ngờ hơn)."""
    out: dict[str, float] = {}
    base_mask = ~scores["is_synthetic"].eq(True)
    out["base"] = float(np.mean(anomaly[base_mask.to_numpy()])) if base_mask.any() else 0.0
    for kind in ("attack", "promotion", "control"):
        mask = scores["synthetic_kind"].eq(kind).to_numpy()
        out[kind] = float(np.mean(anomaly[mask])) if mask.any() else 0.0
    return out


def _reference_from_summary(summary: dict) -> dict:
    """Lấy B3 (hoặc mức cao nhất sẵn có) làm mốc so sánh."""
    mixed = summary.get("mixed_metrics", {}) or {}
    synth = summary.get("synthetic_metrics", {}) or {}
    preferred = [k for k in synth if k.startswith("B3_")]
    key = preferred[0] if preferred else (max(synth) if synth else None)
    if key is None:
        return {}
    return {
        "model": key,
        "mixed": mixed.get(key, {}),
        "synthetic": synth.get(key, {}),
    }


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        "# TV5 (Chi) — B4 tùy chọn: Isolation Forest / LOF novelty trên Validation",
        "",
        f"- Run dir: `{summary['run_dir']}`",
        f"- Train (fit không nhãn): **{summary['n_train']:,}** review",
        f"- Validation (chấm): **{summary['n_val']:,}** review",
        f"- Đặc trưng B2/B3: **{summary['n_features']}** cột",
        "- Test: **không chạm**.",
        "",
        "## 1. So sánh review-level",
        "",
        "| Mô hình | Synthetic-only AUC | Synthetic-only AP | Mixed AUC | Mixed AP | Recall@mixed-threshold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ref = summary.get("b3_reference", {})
    if ref:
        rm = ref.get("mixed", {})
        rs = ref.get("synthetic", {})
        lines.append(
            f"| {ref['model']} (tham chiếu) | {rs.get('auc_roc', float('nan')):.4f} | "
            f"{rs.get('average_precision', float('nan')):.4f} | "
            f"{rm.get('auc_roc', float('nan')):.4f} | "
            f"{rm.get('average_precision', float('nan')):.4f} | "
            f"{rs.get('recall_at_mixed_threshold', float('nan')):.4f} |"
        )
    for name, m in summary["methods"].items():
        sm, mm = m["synthetic"], m["mixed"]
        lines.append(
            f"| B4 · {name} | {sm.get('auc_roc', float('nan')):.4f} | "
            f"{sm.get('average_precision', float('nan')):.4f} | "
            f"{mm.get('auc_roc', float('nan')):.4f} | "
            f"{mm.get('average_precision', float('nan')):.4f} | "
            f"{sm.get('recall_at_mixed_threshold', float('nan')):.4f} |"
        )

    lines += [
        "",
        "## 2. Điểm bất thường trung bình theo loại",
        "",
        "Điểm B4 là **percentile so với phân bố điểm của Train** (0–1; cao hơn = bất thường",
        "hơn), không phải xác suất. Phép hiệu chuẩn chỉ dùng Train, không dùng nhãn/Val.",
        "",
        "| Mô hình | Nền | Attack | Promotion | Control |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in summary["methods"].items():
        k = m["per_kind_mean_score"]
        lines.append(
            f"| B4 · {name} | {k.get('base', float('nan')):.4f} | "
            f"{k.get('attack', float('nan')):.4f} | {k.get('promotion', float('nan')):.4f} | "
            f"{k.get('control', float('nan')):.4f} |"
        )

    lines += [
        "",
        "## 3. Đọc kết quả",
        "",
        "- B4 **không dùng nhãn** khi fit; chỉ Train được dùng để học phân bố bình thường.",
        "- Nếu B4 vượt B3 ở Synthetic-only AP, đó là tín hiệu bất thường hành vi/nhóm",
        "  có ích; nếu không, B3 học có giám sát vẫn là mức chính.",
        "- B4 chỉ là thử nghiệm tùy chọn, không tham gia chốt τ và không mở Test.",
        "- Kết quả phụ thuộc artifact GĐ2 và một seed injection trên Validation.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args) -> dict:
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    features_dir = Path(args.features_dir).resolve() if args.features_dir else run_dir / "features"

    summary_in = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    scores = _load_scores(run_dir)
    features = _load_features(features_dir)

    cfg = _load_yaml(args.synthetic_config).get("b4", {}) if args.synthetic_config else {}
    prefixes = tuple(args.feature_prefixes or cfg.get("feature_prefixes", DEFAULT_PREFIXES))
    feature_cols = select_feature_columns(features, prefixes)

    val_ids = set(scores["review_id"].astype(str))
    feature_ids = features["review_id"].astype(str)
    train_mask = ~feature_ids.isin(val_ids)
    val_mask = feature_ids.isin(val_ids)
    n_train = int(train_mask.sum())
    n_val = int(val_mask.sum())
    if n_train == 0 or n_val == 0:
        raise ValueError(
            f"Không tách được Train/Val từ artifact: train={n_train}, val={n_val}."
        )

    val_features = features.loc[val_mask, ["review_id", *feature_cols]].copy()
    val_features["review_id"] = val_features["review_id"].astype(str)
    merged = scores.assign(review_id=scores["review_id"].astype(str)).merge(
        val_features, on="review_id", how="left", validate="one_to_one"
    )
    if merged[feature_cols].isna().all(axis=1).any():
        missing = int(merged[feature_cols].isna().all(axis=1).sum())
        raise ValueError(f"Có {missing} review Validation không ghép được đặc trưng B4.")

    methods = args.methods or cfg.get("methods", ["isolation_forest", "lof"])
    methods = [str(m).lower() for m in methods]

    print("=" * 78)
    print("  TV5 · B4 (tùy chọn) — ISOLATION FOREST / LOF NOVELTY")
    print("=" * 78)
    print(f"  Run dir    : {run_dir}")
    print(f"  Train/Val  : {n_train:,} / {n_val:,}")
    print(f"  Đặc trưng  : {len(feature_cols)} cột B2/B3")
    print(f"  Phương pháp: {', '.join(methods)}")

    y_mixed = merged["label"].astype(int).to_numpy()
    syn_mask = merged["is_collusion"].eq(True).to_numpy()
    y_syn = syn_mask.astype(int)
    k_values = list(args.k_values or [100, 500, 1000])

    results: dict[str, dict] = {}
    scores_out = merged[[c for c in (
        "review_id", "user_id", "product_id", "timestamp", "label",
        "synthetic_group_id", "synthetic_kind", "is_synthetic", "is_control",
        "is_collusion",
    ) if c in merged.columns]].copy()

    X_train = features.loc[train_mask, feature_cols]
    for method in methods:
        params = dict(cfg.get(method, {}))
        if args.n_estimators and method == "isolation_forest":
            params["n_estimators"] = args.n_estimators
        if args.n_neighbors and method == "lof":
            params["n_neighbors"] = args.n_neighbors
        t0 = time.time()
        detector = train_novelty_detector(X_train, method=method, params=params)
        fit_sec = time.time() - t0
        t0 = time.time()
        anomaly = score_novelty(detector, merged[feature_cols])
        score_sec = time.time() - t0

        mixed = compute_all_metrics(y_mixed, anomaly, k_values=k_values, tune_threshold=True)
        syn = compute_all_metrics(y_syn, anomaly, k_values=k_values, tune_threshold=True)
        best_t = float(mixed.get("best_threshold", np.nan))
        syn["threshold_from_mixed"] = best_t
        syn["recall_at_mixed_threshold"] = (
            float((anomaly[syn_mask] >= best_t).mean()) if syn_mask.any() else 0.0
        )
        syn["mean_score_injected"] = (
            float(anomaly[syn_mask].mean()) if syn_mask.any() else 0.0
        )
        syn["mean_score_base"] = (
            float(anomaly[~syn_mask].mean()) if (~syn_mask).any() else 0.0
        )
        result = {
            "mixed": mixed,
            "synthetic": syn,
            "per_kind_mean_score": _per_kind_mean_score(merged, anomaly),
            "feature_count": int(len(feature_cols)),
            "fit_time_sec": round(fit_sec, 3),
            "score_time_sec": round(score_sec, 3),
        }
        results[method] = result
        scores_out[f"score_B4_{method}"] = anomaly
        print(
            f"  B4·{method:<18} synthetic_AP={syn['average_precision']:.4f} "
            f"mixed_AP={mixed['average_precision']:.4f} "
            f"recall@mixed_t={syn['recall_at_mixed_threshold']:.3f} "
            f"({fit_sec + score_sec:.1f}s)"
        )

    scores_out.to_csv(out_dir / "b4_scores_val.csv", index=False)
    comparison = pd.DataFrame([
        {
            "method": name,
            "synthetic_auc": m["synthetic"].get("auc_roc"),
            "synthetic_ap": m["synthetic"].get("average_precision"),
            "mixed_auc": m["mixed"].get("auc_roc"),
            "mixed_ap": m["mixed"].get("average_precision"),
            "recall_at_mixed_threshold": m["synthetic"].get("recall_at_mixed_threshold"),
            "feature_count": m["feature_count"],
            "fit_time_sec": m["fit_time_sec"],
        }
        for name, m in results.items()
    ])
    comparison.to_csv(out_dir / "b4_comparison_val.csv", index=False)

    summary = {
        "run_dir": str(run_dir),
        "dataset": summary_in.get("dataset"),
        "seed": summary_in.get("seed"),
        "n_train": n_train,
        "n_val": n_val,
        "n_features": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "methods": results,
        "b3_reference": _reference_from_summary(summary_in),
        "note": "B4 là thử nghiệm tùy chọn; không dùng nhãn khi fit, không chấm Test.",
    }
    _write_json(out_dir / "b4_summary.json", summary)
    _write_report(out_dir / "b4_report.md", summary)
    print(f"\n  Đã lưu → {out_dir / 'b4_summary.json'}")
    print(f"  Báo cáo → {out_dir / 'b4_report.md'}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="TV5 B4: Isolation Forest/LOF novelty")
    ap.add_argument("--run-dir", default="outputs/synthetic/yelpzip")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--features-dir", default=None)
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    ap.add_argument("--methods", nargs="+", default=None,
                    choices=["isolation_forest", "lof"])
    ap.add_argument("--feature-prefixes", nargs="+", default=None)
    ap.add_argument("--n-estimators", type=int, default=None)
    ap.add_argument("--n-neighbors", type=int, default=None)
    ap.add_argument("--k-values", type=int, nargs="+", default=None)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    return run(args)


if __name__ == "__main__":
    main()
