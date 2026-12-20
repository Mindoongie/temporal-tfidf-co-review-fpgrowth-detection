"""Đồ thị hai phía user–nhà hàng trong 30 ngày kết thúc vào Chủ nhật."""
from collections import Counter, defaultdict, deque

import pandas as pd

from src.data.snapshot import LeakageError, assert_date_only


def graph_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """Một dòng mỗi review, cùng nhà hàng và cùng tuần nhận cùng thống kê."""
    rows = reviews[["review_id", "user_id", "product_id", "timestamp"]].copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"])
    assert_date_only(rows["timestamp"])
    weeks = rows["timestamp"].dt.to_period("W-SUN").dt.end_time.dt.normalize()
    if "snapshot_id" in reviews and not weeks.dt.strftime("%Y-%m-%d").eq(
        reviews["snapshot_id"]
    ).fillna(False).all():
        raise LeakageError("snapshot_id phải là Chủ nhật cuối tuần của review")

    rows["week"] = weeks
    rows = rows.sort_values("timestamp")
    first_seen = {}
    window = deque()
    result = []
    for cutoff, batch in rows.groupby("week", sort=True):
        start = cutoff - pd.Timedelta(days=29)
        while window and window[0][0] < start:
            window.popleft()
        for _, user, product, day, _ in batch.itertuples(index=False, name=None):
            first_seen.setdefault(user, day)
            window.append((day, user, product))

        # Dựng lại từ cửa sổ ngắn để cạnh lặp còn hiệu lực đến lần cuối.
        users = defaultdict(set)
        products = defaultdict(set)
        for _, user, product in window:
            users[product].add(user)
            products[user].add(product)

        stats = {}
        for p in batch["product_id"].unique():
            n = len(users[p])
            shared = Counter(q for u in users[p] for q in products[u] if q != p)
            best = max((k / (n + len(users[q]) - k) for q, k in shared.items()), default=0.0)
            # Cụm gồm p và các nhà hàng có ít nhất hai reviewer chung với p.
            peers = [k for k in shared.values() if k >= 2]
            density = (n + sum(peers)) / (n * (1 + len(peers))) if peers else 0.0
            stats[p] = (
                n, sum(first_seen[u] >= start for u in users[p]) / n,
                max(shared.values(), default=0), best, len(peers), int(bool(peers)), density,
            )
        result.extend((rid, *stats[p]) for rid, p in zip(batch["review_id"], batch["product_id"]))

    return pd.DataFrame(result, columns=[
        "review_id", "gra_reviewers_30d", "gra_new_reviewer_ratio_30d",
        "gra_max_shared_30d", "gra_max_jaccard_30d", "gra_peer_count_30d",
        "gra_has_group", "gra_density_30d",
    ])
