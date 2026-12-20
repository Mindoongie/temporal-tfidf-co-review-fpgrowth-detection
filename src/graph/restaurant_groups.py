"""Tìm nhóm theo thành phần liên thông trên đồ thị nhà hàng."""
from collections import defaultdict
from itertools import combinations

import pandas as pd

from src.data.snapshot import assert_date_only


def restaurant_groups(window: pd.DataFrame, min_shared: int = 3) -> list[dict]:
    """Nối hai nhà hàng khi có đủ người chung. Giữ người thuộc giao ở ít nhất một cạnh."""
    products = defaultdict(set)
    for user, product in window[["user_id", "product_id"]].itertuples(index=False, name=None):
        products[user].add(product)
    shared = defaultdict(set)
    for user, places in products.items():
        for pair in combinations(sorted(places), 2):
            shared[pair].add(user)

    neighbors = defaultdict(set)
    members = defaultdict(set)
    for (left, right), users in shared.items():
        if len(users) >= min_shared:
            neighbors[left].add(right)
            neighbors[right].add(left)
            members[left].update(users)
            members[right].update(users)

    groups = []
    seen = set()
    for root in sorted(neighbors):
        if root in seen:
            continue
        stack = [root]
        component = set()
        while stack:
            p = stack.pop()
            if p not in component:
                component.add(p)
                stack.extend(neighbors[p] - component)
        seen.update(component)
        users = set().union(*(members[p] for p in component))
        groups.append(dict(user_ids=sorted(users), product_ids=sorted(component), support=len(component)))
    return groups


def directional_groups(window: pd.DataFrame, agreement: float = 0.85) -> list[dict]:
    """Tách hai chiều sao trước khi nối, kiểm lại trên cả các cạnh trái chiều."""
    out = []
    for mask in (window.rating.le(2), window.rating.ge(4)):
        for group in restaurant_groups(window.loc[mask]):
            if group["support"] < 3:
                continue
            inside = window.user_id.isin(group["user_ids"]) & window.product_id.isin(group["product_ids"])
            if mask.fillna(False)[inside].mean() >= agreement:
                out.append(group)
    return out


def weekly_windows(reviews: pd.DataFrame):
    """Cửa sổ kết thúc Chủ nhật, chỉ phát hiện ở các tuần Validation."""
    if not reviews["split"].isin(["train", "val"]).all():
        raise ValueError("Chỉ nhận Train và Validation")
    cols = ["review_id", "user_id", "product_id", "timestamp", "rating"]
    rows = reviews[cols].sort_values("timestamp", kind="stable").reset_index(drop=True)
    days = rows["timestamp"]
    assert_date_only(days)
    val = reviews.loc[reviews["split"] == "val", "timestamp"]
    cutoffs = val.dt.to_period("W-SUN").dt.end_time.dt.normalize().drop_duplicates().sort_values()
    if not cutoffs.empty and (reviews.loc[reviews["split"] == "train", "timestamp"].max()
                              >= cutoffs.iloc[0] - pd.Timedelta(days=6)):
        raise ValueError("Train và Validation phải tách tại ranh giới tuần")
    for cutoff in cutoffs:
        lo = days.searchsorted(cutoff - pd.Timedelta(days=29))
        hi = days.searchsorted(cutoff, side="right")
        yield cutoff, rows.iloc[lo:hi]
