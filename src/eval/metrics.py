"""
metrics.py
Metric đoán review bị bộ lọc Yelp ẩn (lớp 1). AP là metric chính, kèm AUC và khoảng tin cậy bootstrap.

Thước đo chuẩn:
  1. AUC-ROC            — Khả năng phân hạng tổng thể (threshold-independent)
  2. Average Precision  — Độ chính xác trung bình theo Precision-Recall (nhạy khi mất cân bằng lớp)
  3. F1 Binary          — Cân bằng Precision/Recall tại ngưỡng vận hành
  4. Precision@K        — Tỷ lệ review bị lọc trong K review có điểm cao nhất
  5. Recall@K           — Phần review bị lọc tìm được trong K review có điểm cao nhất

Quy tắc chống rò rỉ ngưỡng:
  - Mặc định chỉ tính metric xếp hạng (AP, AUC, Precision@K, Recall@K), không tính F1.
  - Trên Validation: tune_threshold=True để tìm ngưỡng có F1 tốt nhất.
  - Trên Test cuối: truyền threshold=<ngưỡng đã chốt từ Validation>, không dò lại ngưỡng trên Test.
"""

import warnings
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k_values: Optional[List[int]] = None,
    threshold: Optional[float] = None,
    tune_threshold: bool = False,
) -> Dict[str, float]:
    """
    Tính toàn bộ thước đo chuẩn.

    Parameters
    ----------
    y_true : array-like — nhãn (1 = bị bộ lọc Yelp ẩn)
    y_prob : array-like — điểm dự đoán lớp 1
    k_values : list[int] — danh sách giá trị K cho Precision@K và Recall@K
    threshold : float — ngưỡng đã chốt từ Validation, dùng trên Test. Không truyền thì không tính F1
    tune_threshold : bool — chỉ bật trên Validation, để tìm best_threshold
    """
    if threshold is not None and tune_threshold:
        raise ValueError("Chỉ chọn một: dò ngưỡng (Validation) hoặc áp ngưỡng đã chốt (Test).")
    if k_values is None:
        k_values = [100, 500, 1000]

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    results: Dict[str, float] = {}

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        results['auc_roc'] = float('nan')
        results['average_precision'] = float('nan')
    else:
        results['auc_roc'] = float(roc_auc_score(y_true, y_prob))
        results['average_precision'] = float(average_precision_score(y_true, y_prob))

    if threshold is not None:
        y_pred = (y_prob >= threshold).astype(int)
        results['threshold_used'] = float(threshold)
        results['f1_binary'] = float(f1_score(y_true, y_pred, zero_division=0))
        results['precision_binary'] = float(precision_score(y_true, y_pred, zero_division=0))
        results['recall_binary'] = float(recall_score(y_true, y_pred, zero_division=0))

    n = len(y_true)
    for k in k_values:
        if k <= 0 or k > n:
            if k > n:
                warnings.warn(
                    f"Bỏ qua Precision@{k}/Recall@{k} vì số mẫu ({n}) < K ({k}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            results[f'precision@{k}'] = float('nan')
            results[f'recall@{k}'] = float('nan')
        else:
            p_at_k, r_at_k = precision_recall_at_k(y_true, y_prob, k)
            results[f'precision@{k}'] = p_at_k
            results[f'recall@{k}'] = r_at_k

    if tune_threshold:
        best_thresh, best_f1, best_p, best_r = find_best_threshold(y_true, y_prob)
        results['best_threshold'] = best_thresh
        results['f1_at_best_threshold'] = best_f1
        results['precision_at_best_threshold'] = best_p
        results['recall_at_best_threshold'] = best_r

    return results


def precision_recall_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int,
) -> Tuple[float, float]:
    """
    Tính Precision@K và Recall@K theo thứ tự điểm giảm dần.

    Các review bằng điểm nhau ở vị trí K được tính bằng giá trị kỳ vọng khi chọn ngẫu nhiên trong số đó. Không lấy
    theo thứ tự dòng, vì file nguồn xếp review bị lọc trước (docs/data.md) nên thứ tự dòng chứa nhãn.
    Nếu k <= 0 hoặc k > len(y_true), trả về (nan, nan) để tránh báo cáo sai lệch.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)

    if k <= 0 or k > n or n == 0:
        return float('nan'), float('nan')

    cut = np.partition(y_prob, n - k)[n - k]            # điểm của review đứng thứ K
    above, tied = y_prob > cut, y_prob == cut
    n_pos_in_top_k = y_true[above].sum() + (k - above.sum()) * y_true[tied].mean()
    total_pos = int(y_true.sum())

    precision_at_k = n_pos_in_top_k / float(k)
    recall_at_k = (n_pos_in_top_k / float(total_pos)) if total_pos > 0 else 0.0

    return float(precision_at_k), float(recall_at_k)


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Tìm ngưỡng tối ưu F1 chính xác thông qua Precision-Recall curve.

    Returns
    -------
    (best_threshold, best_f1, best_precision, best_recall)
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(np.unique(y_true)) < 2 or y_true.sum() == 0:
        return 0.5, 0.0, 0.0, 0.0

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve trả về len(thresholds) == len(precisions) - 1
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    # np.where vẫn tính cả hai nhánh, nên chặn cảnh báo chia 0 tại đây.
    with np.errstate(invalid="ignore", divide="ignore"):
        f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)

    if len(f1s) == 0:
        return 0.5, 0.0, 0.0, 0.0

    best_idx = int(np.argmax(f1s))
    return (
        float(thresholds[best_idx]),
        float(f1s[best_idx]),
        float(p[best_idx]),
        float(r[best_idx]),
    )


def print_evaluation_report(
    metrics_dict: Dict[str, float],
    model_name: str = "Model",
    split_name: str = "Validation",
):
    """In báo cáo đánh giá theo thứ tự thước đo rõ ràng."""
    print(f"\n{'=' * 64}")
    print(f"  ĐÁNH GIÁ: {model_name} trên tập {split_name}")
    print(f"{'=' * 64}")
    print(f"  {'Metric':<32} {'Value':>12}")
    print(f"  {'-' * 46}")

    priority = [
        'auc_roc',
        'average_precision',
        'threshold_used',
        'f1_binary',
        'precision_binary',
        'recall_binary',
        'best_threshold',
        'f1_at_best_threshold',
        'precision_at_best_threshold',
        'recall_at_best_threshold',
    ]

    for key in priority:
        if key in metrics_dict:
            print(f"  {key:<32} {metrics_dict[key]:>12.4f}")

    k_keys = [k for k in metrics_dict.keys() if '@' in k]
    if k_keys:
        # Sắp xếp tăng dần theo K số học (100 -> 500 -> 1000)
        k_keys_sorted = sorted(
            k_keys,
            key=lambda name: (int(name.split('@')[1]), name.split('@')[0]),
        )
        print(f"  {'-' * 46}")
        for key in k_keys_sorted:
            val = metrics_dict[key]
            val_str = f"{val:>12.4f}" if not np.isnan(val) else f"{'N/A (N<K)':>12}"
            print(f"  {key:<32} {val_str}")

    print(f"{'=' * 64}")


def compare_models(
    results: Dict[str, Dict[str, float]],
    primary_metric: str = 'average_precision',
) -> pd.DataFrame:
    """
    So sánh các model trên cùng tập thước đo, sắp xếp theo primary_metric giảm dần.
    """
    df = pd.DataFrame(results).T
    df.index.name = 'model'

    if primary_metric in df.columns:
        df = df.sort_values(primary_metric, ascending=False)

    return df


class _Ranked:
    """AP và AUC có trọng số trên một thứ hạng cố định: chỉ sắp xếp một lần nên bootstrap nhanh."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-score, kind="mergesort")
        s = score[self.order]
        self.ends = np.append(np.flatnonzero(s[1:] != s[:-1]), len(s) - 1)   # điểm bằng nhau tính chung một bậc
        self.y = y[self.order].astype(float)

    def __call__(self, w: np.ndarray) -> Tuple[float, float]:
        w = w[self.order]
        tp, n = np.cumsum(w * self.y)[self.ends], np.cumsum(w)[self.ends]
        pos = np.diff(tp, prepend=0.0)
        neg = np.diff(n, prepend=0.0) - pos
        P, N = tp[-1], n[-1] - tp[-1]
        if P == 0 or N == 0:
            return float("nan"), float("nan")
        ap = float(np.sum(pos * tp / np.maximum(n, 1e-12)) / P)
        return ap, float(np.sum(neg * (tp - pos / 2)) / (P * N))


def bootstrap_compare(
    y_true: np.ndarray,
    scores: Dict[str, np.ndarray],
    groups: Optional[np.ndarray] = None,
    baseline: Union[str, Dict[str, str], None] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """AP, AUC và khoảng tin cậy 95% của từng mô hình, kèm chênh lệch AP so với `baseline`.

    groups: lấy mẫu lại theo cụm (truyền user_id). Nhãn của các review cùng user rất giống nhau, lấy mẫu từng review
    sẽ cho khoảng tin cậy hẹp giả tạo. Mọi mô hình dùng chung các lần lấy mẫu nên chênh lệch là so sánh theo cặp.
    baseline: một tên dùng chung cho mọi mô hình, hoặc dict {mô hình: mốc so sánh riêng}.
    """
    base = baseline if isinstance(baseline, dict) else dict.fromkeys(scores, baseline)
    y = np.asarray(y_true).astype(int)
    codes = np.arange(len(y)) if groups is None else pd.factorize(np.asarray(groups))[0]
    G = int(codes.max()) + 1
    ranked = {k: _Ranked(y, np.asarray(v, dtype=float)) for k, v in scores.items()}
    rng = np.random.default_rng(seed)
    boot = {k: np.empty((n_boot, 2)) for k in scores}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)
        for k, f in ranked.items():
            boot[k][b] = f(w)
    one, rows = np.ones(len(y)), []
    ci = lambda a: np.nanpercentile(a, [2.5, 97.5])
    for k, f in ranked.items():
        ap, auc = f(one)
        row = {"model": k, "ap": ap, "ap_lo": ci(boot[k][:, 0])[0], "ap_hi": ci(boot[k][:, 0])[1],
               "auc": auc, "auc_lo": ci(boot[k][:, 1])[0], "auc_hi": ci(boot[k][:, 1])[1]}
        if base.get(k) is not None:
            d = boot[k][:, 0] - boot[base[k]][:, 0]
            row |= {"dap": ap - ranked[base[k]](one)[0], "dap_lo": ci(d)[0], "dap_hi": ci(d)[1]}
        rows.append(row)
    return pd.DataFrame(rows)
