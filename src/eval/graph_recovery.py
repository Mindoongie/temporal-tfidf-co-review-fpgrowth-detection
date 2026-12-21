"""Đánh giá ngoại tuyến các cảnh báo đã phát theo tuần, không dùng nhãn Yelp."""
import json
from collections import defaultdict

import pandas as pd

from src.data.config import load_config
from src.data.dataset import load_reviews
from src.data.io import write_table
from src.eval.synthetic_injection import (
    InjectionConfig, group_recovery_curve, inject_collusion, match_groups, select_tau,
)
from src.graph.group_scores import WindowGraph
from src.graph.restaurant_groups import directional_groups, restaurant_groups, weekly_windows
from src.patterns.groups import MiningConfig, mine_group_versions, mine_once, versions_to_tables

OFFICIAL = "p3_official"
INPUT = ["review_id", "user_id", "product_id", "timestamp", "rating", "split"]


def experiment_data(name):
    if name not in {"yelpnyc", "yelpnyc_dev"}:
        raise ValueError(name)
    rows = load_reviews(name)
    return rows.loc[rows.split.isin(["train", "val"]), INPUT].copy()


def simulate(rows, config, seed):
    if not rows.split.isin(["train", "val"]).all():
        raise ValueError("Không bơm trên Test")
    train = rows.loc[rows.split == "train", INPUT]
    val = rows.loc[rows.split == "val", INPUT]
    cfg = InjectionConfig.from_dict({**config["injection"], "seed": seed})
    truth = inject_collusion(train, val, cfg)
    if (truth.metadata["n_collusion_groups"], truth.metadata["n_control_groups"]) != (
        cfg.n_collusion_groups, cfg.n_control_groups
    ):
        raise ValueError("Không tạo đủ nhóm theo cấu hình")
    return pd.concat([train, truth.target[INPUT]], ignore_index=True), truth


def lcm_reference(window, cutoff, mining):
    # Đối chứng từ mã P3 hiện có, mỗi nhà hàng là một giao dịch trong cùng 30 ngày.
    cfg = MiningConfig(tx={**mining, "transaction_mode": "product"})
    versions = [{**g, "mined_through": str(cutoff.date())} for g in mine_once(window, cfg)]
    tables = versions_to_tables(versions)
    members = tables["group_members"].groupby("group_id").user_id.agg(list)
    products = tables["group_products"].groupby("group_id").product_id.agg(list)
    return [dict(user_ids=members[g.group_id], product_ids=products[g.group_id], support=g.support)
            for g in tables["groups"].itertuples()]


def official_alerts(rows, mining):
    """Nhóm theo cấu hình chính thức của P3 (feat_patterns), khai phá trên dữ liệu đã bơm.

    Khác `lcm_reference`: giao dịch là nhà hàng × 28 ngày trên toàn bộ lịch sử, không phải cửa sổ 30 ngày.
    Cùng quy tắc phát cảnh báo: chỉ ở tuần có review của thành viên tại nhà hàng chung.
    """
    val_start = rows.loc[rows.split == "val", "timestamp"].min()
    cfg = MiningConfig(tx=mining)
    # Bỏ các mốc trước Validation cho nhanh. Tuần Validation đầu tiên vẫn xuất mọi nhóm đang có.
    cfg.min_history_days = max(cfg.min_history_days, (val_start - rows.timestamp.min()).days)
    history = defaultdict(list)
    for version in mine_group_versions(rows, cfg):
        history[version["group_id"]].append(version)
    members = {u for versions in history.values() for u in versions[0]["user_ids"]}
    reviews = defaultdict(list)
    kept = rows.loc[rows.user_id.isin(members)]
    for rid, user, place, day in zip(kept.review_id, kept.user_id, kept.product_id, kept.timestamp):
        reviews[user, place].append((rid, day))
    week = pd.Timedelta(days=7)
    for versions in history.values():
        starts = [pd.Timestamp(v["mined_through"][:10]) for v in versions]
        for version, start, end in zip(versions, starts, [*starts[1:], pd.Timestamp.max]):
            evidence = [r for u in version["user_ids"] for p in version["product_ids"] for r in reviews[u, p]]
            weeks = {day.to_period("W-SUN").end_time.normalize() for _, day in evidence if day >= val_start}
            for cutoff in sorted(c for c in weeks if start <= c < end):
                seen = [(rid, day) for rid, day in evidence if day <= cutoff]
                yield dict(user_ids=version["user_ids"], product_ids=version["product_ids"],
                           support=version["support"], method=OFFICIAL, mined_through=str(cutoff.date()),
                           review_ids=[rid for rid, day in seen if day > cutoff - week],
                           window_review_ids=[rid for rid, _ in seen])


def weekly_alerts(rows, mining, compare=True, *, rank=False):
    for cutoff, window in weekly_windows(rows):
        graph = None
        groups = {"directional": directional_groups(window)}
        if not rank:
            groups["graph"] = restaurant_groups(window)
        if compare:
            groups["lcm"] = lcm_reference(window, cutoff, mining)
        # Chỉ tính độ phủ cho review của tuần hiện tại. Không gán ngược về tuần trước.
        batch_start = cutoff - pd.Timedelta(days=6)
        for method, candidates in groups.items():
            for group in candidates:
                evidence = window.loc[window.user_id.isin(group["user_ids"])
                                      & window.product_id.isin(group["product_ids"])]
                current = evidence.loc[evidence.timestamp >= batch_start]
                if current.empty:
                    continue
                edges = len(evidence.drop_duplicates(["user_id", "product_id"]))
                density = edges / (len(group["user_ids"]) * len(group["product_ids"]))
                alert = dict(**group, method=method, mined_through=str(cutoff.date()),
                             review_ids=current.review_id.tolist(), density=density,
                             window_review_ids=evidence.review_id.tolist())
                yield alert
                if method != "lcm" and group["support"] >= 3 and density >= 0.55:
                    dense = {**alert, "method": method + "_dense"}
                    if method == "directional":
                        earlier = evidence.loc[evidence.timestamp < batch_start, "user_id"]
                        dense["recurring"] = len(set(current.user_id).intersection(earlier)) >= 2
                        if rank:
                            if graph is None:
                                graph = WindowGraph(window)
                            dense.update(graph.scores(group, evidence, batch_start))
                    yield dense
                    if dense.get("recurring"):
                        yield {**dense, "method": "recurring"}


def summarize_alerts(alerts, method):
    # Chỉ gộp sau khi phát hiện. Cùng tập thành viên giữ lần có support lớn nhất.
    distinct = {}
    covered = set()
    for alert in alerts:
        if alert["method"] != method:
            continue
        covered.update(alert["review_ids"])
        key = tuple(sorted(alert["user_ids"]))
        if key not in distinct or alert["support"] > distinct[key]["support"]:
            distinct[key] = alert
    ranked = sorted(distinct.values(), key=lambda a: (-a["support"], -len(a["user_ids"]),
                                                      a["mined_through"], sorted(a["user_ids"])))
    return [dict(a, group_id=f"{method}_{i}") for i, a in enumerate(ranked)], covered


def _with_campaign_hits(truth, candidates):
    """Sau phát hiện và xếp hạng, nối review thật sự có trong cửa sổ với nhóm bơm."""
    injected = {rid: (gid, product) for rid, gid, product in truth.injected[
        ["review_id", "synthetic_group_id", "product_id"]
    ].itertuples(index=False, name=None)}
    out = []
    for candidate in candidates:
        hits = defaultdict(set)
        for rid in candidate["window_review_ids"]:
            if rid in injected:
                gid, product = injected[rid]
                hits[gid].add(product)
        out.append({**candidate, "campaign_hits": dict(hits)})
    return out


def calibration_curve(truth, candidates, evaluation):
    meta = truth.group_meta
    candidates = _with_campaign_hits(truth, candidates)
    return group_recovery_curve(meta[~meta.is_control], truth.group_members, candidates,
                                evaluation["tau_grid"], meta[meta.is_control])


def calibrate(curves, evaluation):
    data = pd.concat(curves)
    avg = data.groupby("tau", as_index=False).mean()
    chosen = select_tau(avg, **evaluation["tau_selection"])
    # select_tau ép số lượng sang int. Báo tổng của các seed, tránh cắt phần thập phân.
    selected = data.loc[data.tau == chosen["tau"]]
    chosen.update(method=FINAL, n_candidates=int(selected.n_candidates.sum()), n_gt=int(selected.n_gt.sum()))
    return chosen


def evaluate(truth, candidates, covered, tau, top_k):
    candidates = _with_campaign_hits(truth, candidates)
    meta = truth.group_meta
    positives = meta[~meta.is_control]
    controls = meta[meta.is_control]
    result = match_groups(positives, truth.group_members, candidates, tau)
    control = match_groups(controls, truth.group_members, candidates, tau)
    matches = result.pop("matches")
    found = {m["gt_group_id"] for m in matches}
    flagged = {m["gt_group_id"] for m in control["matches"]}
    for kind, frame in positives.groupby("kind"):
        result[kind + "_recovered"] = int(frame.group_id.isin(found).sum())
        result[kind + "_n"] = len(frame)
    for k in top_k:
        result[f"top_{k}"] = match_groups(positives, truth.group_members,
                                         candidates[:k], tau)["candidate_recall"]
    inj = truth.injected
    real = set(truth.target.review_id) - set(inj.review_id)
    result.update(control_matched=len(flagged), control_n=len(controls),
                  control_rate=control["candidate_recall"], covered_real=len(covered & real),
                  n_real=len(real), coverage=len(covered & real) / len(real),
                  coverage_injected=inj.loc[~inj.is_control, "review_id"].isin(covered).mean())
    targets = defaultdict(set)
    for gid, p in truth.group_products.itertuples(index=False, name=None):
        targets[gid].add(p)
    by_id = {c["group_id"]: c for c in candidates}
    matched = {m["gt_group_id"]: by_id[m["candidate_group_id"]] for m in matches + control["matches"]}
    details = []
    for g in meta.itertuples():
        alert = matched.get(g.group_id, {})
        places = set(alert.get("product_ids", []))
        details.append(dict(group_id=g.group_id, kind=g.kind, matched=bool(alert),
                            size=g.size, targets=len(targets[g.group_id]),
                            hits=len(alert.get("campaign_hits", {}).get(g.group_id, ())), predicted=len(places),
                            cutoff=alert.get("mined_through", "")))
    positive_ids = set(positives.group_id)
    campaigns = [d for d in details if d["group_id"] in positive_ids]
    total = sum(d["targets"] for d in campaigns)
    result["target_recall"] = sum(d["hits"] for d in campaigns) / total if total else 0.0
    return result, details


METHODS = ("lcm", "graph", "graph_dense", "directional", "directional_dense", "recurring")
FINAL = "directional_dense"
# Hai phương pháp chỉ dùng quan hệ người–nhà hàng, không phụ thuộc số sao.
FROM_P3 = (OFFICIAL, "lcm")


def _five_star_controls(rows, truth):
    # Chỉ sửa bản sao sau khi bơm. Đầu vào bộ phát hiện không kèm cờ giả lập.
    controls = truth.injected.loc[truth.injected.is_control, "review_id"]
    return rows.assign(rating=rows.rating.mask(rows.review_id.isin(controls), 5))


def check_priority(base, config, tau, seeds):
    """Kiểm tra riêng quy tắc ưu tiên trên các seed chưa dùng để chọn phương pháp."""
    evaluation = config["evaluation"]
    used = set(evaluation["calibration_seeds"] + evaluation["confirmation_seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("Seed kiểm tra ưu tiên phải mới và không trùng nhau")
    records = []
    for seed in seeds:
        rows, truth = simulate(base, config, seed)
        for scenario in ("normal", "five_star_controls"):
            sample = rows if scenario == "normal" else _five_star_controls(rows, truth)
            alerts = list(weekly_alerts(sample, {}, compare=False))
            for method in (FINAL, "recurring"):
                candidates, covered = summarize_alerts(alerts, method)
                result, _ = evaluate(truth, candidates, covered, tau, evaluation["top_k"])
                records.append(dict(seed=seed, scenario=scenario, method=method, **result))
    return pd.DataFrame(records)


def run_experiment(name, config, output, workers=1):
    from joblib import Parallel, delayed

    evaluation = config["evaluation"]
    pilot = evaluation["calibration_seeds"]
    confirmation = evaluation["confirmation_seeds"]
    if not pilot or not confirmation or len(set(pilot + confirmation)) != len(pilot + confirmation):
        raise ValueError("Cần hai bộ seed khác nhau, không trùng lặp")
    output.mkdir(parents=True, exist_ok=True)
    mining = load_config()["mining"]
    base = experiment_data(name)

    def score(phase, seed, truth, alerts, tau):
        metrics, details = [], []
        for method in (OFFICIAL, *METHODS):
            info = dict(phase=phase, seed=seed, method=method)
            candidates, covered = summarize_alerts(alerts, method)
            result, groups = evaluate(truth, candidates, covered, tau, evaluation["top_k"])
            metrics.append({**info, **result})
            details.extend({**info, "tau": tau, **g} for g in groups)
        return metrics, details

    def trial(seed):
        rows, truth = simulate(base, config, seed)
        for key, table in truth.ground_truth().items():
            if key != "group_meta":
                write_table(table, output / str(seed), key)
        alerts = [*official_alerts(rows, mining), *weekly_alerts(rows, mining)]
        return rows, truth, alerts

    def calibrate_seed(seed):
        rows, truth, alerts = trial(seed)
        candidates, _ = summarize_alerts(alerts, FINAL)
        curve = calibration_curve(truth, candidates, evaluation).assign(seed=seed)
        return curve, [score("pilot", seed, truth, alerts, 0.5)]

    pool = Parallel(n_jobs=workers, verbose=10)
    pilots = pool(delayed(calibrate_seed)(seed) for seed in pilot)
    curves = [curve for curve, _ in pilots]
    chosen = calibrate(curves, evaluation)
    tau = chosen["tau"]
    print(f"Chốt Jaccard {tau}", flush=True)
    pd.concat(curves).to_csv(output / "tau_curve.csv", index=False)
    (output / "selection.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    def confirm_seed(seed):
        rows, truth, alerts = trial(seed)
        scored = [score("confirmation", seed, truth, alerts, tau)]
        if tau != 0.5:
            scored.append(score("fixed_05", seed, truth, alerts, 0.5))
        stressed = [a for a in alerts if a["method"] in FROM_P3]
        stressed.extend(weekly_alerts(_five_star_controls(rows, truth), mining, compare=False))
        return [*scored, score("five_star_controls", seed, truth, stressed, tau)]

    scored = [s for _, batch in pilots for s in batch]
    scored += [s for batch in pool(delayed(confirm_seed)(seed) for seed in confirmation) for s in batch]
    results = pd.DataFrame([m for metrics, _ in scored for m in metrics])
    results.to_csv(output / "by_seed.csv", index=False)
    pd.DataFrame([d for _, details in scored for d in details]).to_csv(output / "by_group.csv", index=False)
    summary = results.groupby(["phase", "method"]).mean().drop(columns="seed")
    summary.to_csv(output / "summary.csv")
    print(summary[["candidate_recall", "candidate_precision", "control_rate", "target_recall"]])

    # Độ phủ và địa điểm cần xem xét trên Validation nguyên bản, không gắn nhãn.
    original = [*official_alerts(base, mining), *weekly_alerts(base, mining)]
    coverage = []
    for method in (OFFICIAL, *METHODS):
        candidates, covered = summarize_alerts(original, method)
        coverage.append(dict(method=method, groups=len(candidates), covered=len(covered),
                             total=int(base.split.eq("val").sum())))
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    places = [dict(snapshot_id=a["mined_through"], product_id=p, size=len(a["user_ids"]),
                   n_products=a["support"], density=a["density"], recurring=a["recurring"])
              for a in original if a["method"] == FINAL for p in a["product_ids"]]
    pd.DataFrame(places, columns=["snapshot_id", "product_id", "size", "n_products", "density", "recurring"]
                 ).to_csv(output / "restaurant_alerts.csv", index=False)
    if evaluation.get("priority_seeds"):
        parts = pool(delayed(check_priority)(base, config, tau, [seed]) for seed in evaluation["priority_seeds"])
        pd.concat(parts).to_csv(output / "priority_by_seed.csv", index=False)
    return summary
