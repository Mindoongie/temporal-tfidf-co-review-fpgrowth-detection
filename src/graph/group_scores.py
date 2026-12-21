"""Xếp hạng cụm trên đồ thị hai phía của một cửa sổ đã quan sát."""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, log, sqrt

from scipy.stats import hypergeom


class WindowGraph:
    """Mỗi cặp người–nhà hàng là một cạnh, kể cả khi có nhiều review."""

    def __init__(self, window):
        self.visitors = defaultdict(set)
        self.degree = Counter()
        for user, place in window[["user_id", "product_id"]].itertuples(index=False, name=None):
            if user not in self.visitors[place]:
                self.visitors[place].add(user)
                self.degree[user] += 1
        self.edges = sum(self.degree.values())

    def scores(self, group, evidence, batch_start):
        users = set(group["user_ids"])
        places = [self.visitors[p] for p in sorted(group["product_ids"])]
        cosine = [len(a & b) / sqrt(len(a) * len(b)) for a, b in combinations(places, 2)]
        popularity = fsum(cosine) / len(cosine)

        # Ghép ngẫu nhiên các đầu cạnh, bảo toàn bậc của cả hai phía.
        # X = số đầu cạnh từ nhóm người nối tới nhóm nhà hàng đang xét.
        du = sum(self.degree[u] for u in users)
        dp = sum(map(len, places))
        observed = sum(len(users & visitors) for visitors in places)
        log_tail = hypergeom.logsf(observed - 1, self.edges, dp, du)
        surprise = max(0.0, -float(log_tail) / log(10))
        focus = observed / du
        same_direction = max(evidence.rating.le(2).fillna(False).mean(),
                             evidence.rating.ge(4).fillna(False).mean())
        earlier = evidence.timestamp < batch_start
        returning = set(evidence.loc[earlier, "user_id"]) & set(evidence.loc[~earlier, "user_id"])
        returning_share = len(returning) / len(users)
        return dict(popularity=popularity, null_score=surprise,
                    edges_observed=observed, edges_expected=du * dp / self.edges,
                    focus=focus, agreement=float(same_direction), returning_share=returning_share,
                    combined=surprise * focus * same_direction * (1 + returning_share) / 2)
