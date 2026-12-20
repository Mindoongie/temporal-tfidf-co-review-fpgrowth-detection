"""Hiệu chỉnh điểm xếp hạng trên nhóm giả lập và kiểm tra trên seed độc lập."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.graph_recovery import (
    FINAL, _five_star_controls, evaluate, experiment_data, simulate, summarize_alerts, weekly_alerts,
)

BASELINES = ("baseline", "recurring")
SCORES = ("popularity", "null_score", "combined")


def validate_seeds(config):
    old = config["evaluation"]
    previous = old["calibration_seeds"] + old["confirmation_seeds"] + old.get("priority_seeds", [])
    cfg = config["ranking"]
    dev, holdout = cfg["development"], cfg["holdout"]
    if (not dev or not holdout or len(set(dev + holdout)) != len(dev + holdout)
            or set(dev + holdout).intersection(previous)):
        raise ValueError("Seed xếp hạng phải mới và hai tập phải tách biệt")
    if set(cfg["thresholds"]) != set(SCORES) or not all(cfg["thresholds"].values()):
        raise ValueError("Thiếu lưới ngưỡng cho một trong các điểm xếp hạng")


def scored_alerts(rows):
    return [a for a in weekly_alerts(rows, {}, compare=False, rank=True) if a["method"] == FINAL]


def ranked(alerts, method, threshold):
    """Áp ngưỡng từng tuần. Chỉ gộp phiên bản và tính top K khi đánh giá ngoại tuyến."""
    if method in BASELINES:
        keep = [a for a in alerts if method == "baseline" or a["recurring"]]
        return summarize_alerts(keep, FINAL)
    keep = [a for a in alerts if a[method] >= threshold]
    candidates, covered = summarize_alerts(keep, FINAL)
    candidates.sort(key=lambda c: -c[method])
    return candidates, covered


def _measure(alerts, truth, method, threshold, tau, top_k):
    groups, covered = ranked(alerts, method, threshold)
    r, _ = evaluate(truth, groups, covered, tau, top_k)
    return dict(method=method, threshold=threshold, matched=r["n_matched"],
                candidates=r["n_candidates"], groups=r["n_gt"], false_alarms=r["control_matched"],
                controls=r["control_n"], review_coverage=r["coverage_injected"],
                target_recall=r["target_recall"], **{f"top_{k}": r[f"top_{k}"] for k in top_k})


def run_seed(base, config, seed, thresholds, *, stress):
    cfg = config["ranking"]
    top_k = config["evaluation"]["top_k"] if stress else []
    metrics = []

    def measure(scenario, rows, truth):
        alerts = scored_alerts(rows)
        for method, grid in thresholds.items():
            for t in grid:
                score = _measure(alerts, truth, method, t, cfg["match_tau"], top_k)
                metrics.append(dict(seed=seed, scenario=scenario, **score))

    rows, truth = simulate(base, config, seed)
    measure("normal", rows, truth)
    measure("five_star", _five_star_controls(rows, truth), truth)
    if stress:
        # Chỉ thử sau khi khóa ngưỡng. Cho đối chứng kéo dài như nhóm bơm.
        injection = config["injection"]
        long = {**injection, "control_days": injection["campaign_days"]}
        rows, truth = simulate(base, {**config, "injection": long}, seed)
        measure("long_five_star", _five_star_controls(rows, truth), truth)
    return metrics


def pooled(records):
    keys = ["method", "threshold", "scenario"]
    counts = ["matched", "candidates", "groups", "false_alarms", "controls"]
    rates = ["review_coverage", "target_recall"] + [c for c in records if c.startswith("top_")]
    groups = records.groupby(keys, as_index=False)
    out = groups.agg({**dict.fromkeys(counts, "sum"), **dict.fromkeys(rates, "mean")})
    out["precision"] = out.matched / out.candidates.clip(lower=1)
    out["recall"] = out.matched / out.groups
    out["f1"] = 2 * out.matched / (out.candidates + out.groups)
    return out


def select_thresholds(curve, min_recall):
    """Tối đa F1 trung bình hai kịch bản với recall tối thiểu trong từng kịch bản."""
    agg = curve.groupby(["method", "threshold"], as_index=False).agg(
        worst_recall=("recall", "min"), mean_f1=("f1", "mean"), alarms=("false_alarms", "sum"))
    agg["feasible"] = agg.worst_recall >= min_recall
    # Không đạt sàn thì chọn recall cao nhất và ghi rõ trạng thái.
    agg["fallback"] = agg.worst_recall.where(~agg.feasible, 0)
    best = agg.sort_values(["feasible", "fallback", "mean_f1", "alarms", "worst_recall", "threshold"],
                           ascending=[False, False, False, True, False, True]).drop_duplicates("method")
    return best.drop(columns="fallback").reset_index(drop=True)


def paired_intervals(trials, draws=10000, seed=42):
    """Bootstrap theo seed, dùng cùng mẫu cho phương pháp đang xét và baseline."""
    rng = np.random.default_rng(seed)
    rows = []
    for scenario, frame in trials.groupby("scenario"):
        seeds = sorted(frame.seed.unique())
        indices = rng.integers(0, len(seeds), size=(draws, len(seeds)))

        def metrics(part):
            counts = part.set_index("seed").loc[seeds, ["matched", "candidates", "groups"]]
            matches, candidates, groups = counts.to_numpy()[indices].sum(axis=1).T
            return dict(precision=matches / candidates.clip(min=1), recall=matches / groups,
                        f1=2 * matches / (candidates + groups))

        baseline = metrics(frame[frame.method == "baseline"])
        for method, part in frame.groupby("method"):
            if method == "baseline":
                continue
            for metric, values in metrics(part).items():
                lo, hi = np.quantile(values - baseline[metric], [0.025, 0.975])
                rows.append(dict(scenario=scenario, method=method, metric=metric,
                                 delta_low=lo, delta_high=hi))
    return pd.DataFrame(rows)


def run_ranking(name, config, output: Path, workers=1):
    from joblib import Parallel, delayed

    validate_seeds(config)
    cfg = config["ranking"]
    output.mkdir(parents=True, exist_ok=True)
    base = experiment_data(name)

    def run(seeds, thresholds, stress):
        batches = Parallel(n_jobs=workers, verbose=10)(
            delayed(run_seed)(base, config, seed, thresholds, stress=stress) for seed in seeds)
        return pd.DataFrame([r for batch in batches for r in batch])

    grid = {**dict.fromkeys(BASELINES, [0]), **cfg["thresholds"]}
    development = run(cfg["development"], grid, False)
    curve = pooled(development)
    curve.to_csv(output / "development.csv", index=False)
    selected = select_thresholds(curve, cfg["min_recall"])
    locked = {r.method: [r.threshold] for r in selected.itertuples()}
    selection = dict(match_tau=cfg["match_tau"], development=cfg["development"],
                     holdout=cfg["holdout"], choices=selected.to_dict("records"))
    (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(selected.to_string(index=False), flush=True)

    trials = run(cfg["holdout"], locked, True)
    trials.to_csv(output / "by_seed.csv", index=False)
    summary = pooled(trials)
    summary.to_csv(output / "summary.csv", index=False)
    paired_intervals(trials).to_csv(output / "intervals.csv", index=False)
    print(summary.to_string(index=False))

    # Tất cả cảnh báo gốc vẫn có mặt, kể cả dưới ngưỡng. Xếp hạng riêng từng tuần.
    records = []
    for alert in scored_alerts(base):
        row = {key: alert[key] for key in ("mined_through", "support", "density", "recurring",
                                          "edges_observed", "edges_expected", "focus", "agreement",
                                          "returning_share", *SCORES)}
        row.update(size=len(alert["user_ids"]), restaurants="|".join(sorted(alert["product_ids"])))
        for key in SCORES:
            row["pass_" + key] = row[key] >= locked[key][0]
        records.append(row)
    ranking = pd.DataFrame(records, columns=[
        "mined_through", "support", "density", "recurring", "edges_observed", "edges_expected",
        "focus", "agreement", "returning_share", *SCORES, "size", "restaurants",
        *("pass_" + score for score in SCORES),
    ])
    if not ranking.empty:
        ranking = ranking.sort_values(["mined_through", "combined"], ascending=[True, False])
    ranking.to_csv(output / "weekly_scores.csv", index=False)
    return summary
