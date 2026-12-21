"""P3: khai phá nhóm user hay review cùng nhau, theo từng mốc tuần.

Giao dịch: `src.patterns.transactions.build_transactions` (nhà hàng × cửa sổ 28 ngày). Khai phá:
`src.patterns.mining.mine_itemsets` (tập phổ biến đóng kiểu LCM, chính xác, có giới hạn thời gian/RAM).
Nhóm = từ 2 user trở lên cùng có mặt trong ít nhất `min_support` giao dịch.

    versions = mine_group_versions(reviews, cfg)   # list[dict(group_id, user_ids, product_ids, mined_through, support)]
    tables = versions_to_tables(versions, reviews) # groups, group_members, group_products, group_reviews (docs/schema.md)

Giao thức phiên bản:
  * Khai phá tại các mốc `mining_freq` (mặc định `W`, cuối mỗi tuần) trên dữ liệu đã quan sát <= mốc đó.
  * `mined_through` = mốc khai phá. Phiên bản được dùng cho mọi review thuộc lô có mốc quyết định T_k >= mined_through,
    kể cả chính lô vừa khai phá (xem group_features.py).
  * group_id ổn định theo tập thành viên (băm), nên cùng một nhóm qua các mốc là các phiên bản của nhau.
  * Nhóm có ở mốc trước nhưng không còn ở mốc sau -> xuất phiên bản rỗng (product_ids = [], support = 0) để "rút".
  * Giữ MỌI nhóm. Không cắt lấy N nhóm đầu: phần lớn nhóm có cùng support nên cắt sẽ phải phá hòa theo user_id, mà
    thứ tự user_id liên quan tới nhãn (docs/data.md).
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field, replace

import pandas as pd

from src.patterns.mining import MinerConfig, mine_itemsets
from src.patterns.transactions import TxConfig, build_transactions

from ..data.snapshot import make_cutoffs


@dataclass
class MiningConfig:
    mining_freq: str = "W"         # nên trùng tần suất snapshot để nhóm chấm được chính lô vừa khai phá
    min_size: int = 2
    max_len: int | None = 50       # nhóm lớn hơn bị loại (đếm trong stats). LCM không liệt kê tập con nên không cần nhỏ
    min_history_days: int = 60     # bỏ các mốc khai phá quá sớm
    itemsets: str = "closed"       # closed (giữ cả nhóm con có support cao hơn) | maximal (= FP-Max không cắt)
    time_budget_s: float | None = 120.0    # mỗi mốc khai phá; vượt thì dừng với MiningBudgetExceeded
    max_rss_mb: float | None = 4096.0
    max_itemsets: int | None = 200_000
    tx: dict = field(default_factory=dict)   # tham số TxConfig (mục `mining` trong default.yaml)


def group_id_of(users) -> str:
    return "fpg_" + hashlib.sha1("|".join(sorted(users)).encode()).hexdigest()[:12]


def mine_once(observed: pd.DataFrame, cfg: MiningConfig, stats_out: list | None = None) -> list[dict]:
    with warnings.catch_warnings():   # DeprecationWarning của numpy/pandas về timedelta, không ảnh hưởng kết quả
        warnings.simplefilter("ignore", DeprecationWarning)
        tx = build_transactions(observed, TxConfig.from_dict(cfg.tx))
    mem = tx.memberships.groupby("tx_id")["user_id"].apply(list)
    found, st = mine_itemsets(mem.tolist(), _miner(cfg, tx.stats["min_support"]))
    if stats_out is not None:
        stats_out.append({"n_reviews": int(len(observed)), "n_tx": tx.stats["n_tx_final"], **st})
    tx_prod = tx.transactions.set_index("tx_id")["product_id"]
    tx_ids = mem.index.to_numpy()
    out = []
    for g in found:     # đã sắp: support giảm dần, kích thước giảm dần, rồi theo user
        out.append({"group_id": group_id_of(g["items"]), "user_ids": list(g["items"]),
                    "product_ids": sorted(set(tx_prod.loc[tx_ids[list(g["tids"])]])), "support": len(g["tids"])})
    return out


def _miner(cfg: MiningConfig, min_support: int) -> MinerConfig:
    return MinerConfig(min_support=min_support, min_size=cfg.min_size, max_len=cfg.max_len, itemsets=cfg.itemsets,
                       time_budget_s=cfg.time_budget_s, max_rss_mb=cfg.max_rss_mb, max_itemsets=cfg.max_itemsets)


def mine_group_versions(reviews: pd.DataFrame, cfg: MiningConfig) -> list[dict]:
    """Cho kết quả đúng như chạy `mine_once` lại từ đầu ở mỗi tuần, nhưng nhanh hơn nhiều.

    Support chỉ tăng theo thời gian, nên lần có mặt (user, giao dịch) nào không góp vào nhóm nào trên toàn bộ dữ liệu
    thì cũng không góp vào nhóm nào ở các tuần trước. Vì vậy khai phá một lần để loại các lần có mặt đó, rồi mới chạy
    lại từng tuần trên phần còn lại. Bước loại này không đổi kết quả của tuần nào (tests/test_patterns_groups.py so lại
    với `mine_once`).
    Tính chất đó hỏng nếu giao dịch quá đông bị chia nhỏ, nên gặp trường hợp này thì báo lỗi.
    """
    r = reviews[["review_id", "user_id", "product_id", "timestamp"]]
    txcfg = TxConfig.from_dict(cfg.tx)
    tx = build_transactions(r, txcfg)
    if tx.stats["n_hot_tx_raw"]:
        raise ValueError(f"{tx.stats['n_hot_tx_raw']} giao dịch vượt max_tx_size={txcfg.max_tx_size}; "
                         "khai phá theo tuần cần max_tx_size lớn hơn hoặc null")
    # Ngày user bắt đầu có mặt trong từng giao dịch
    m = tx.review_tx.merge(r[["review_id", "user_id", "timestamp"]], on="review_id")
    m = m.groupby(["tx_id", "user_id"], as_index=False)["timestamp"].min()
    mcfg = _miner(cfg, txcfg.min_support)
    product = dict(zip(tx.transactions["tx_id"], tx.transactions["product_id"]))

    def mine(present: dict[int, list[str]], c: MinerConfig) -> list[tuple[tuple, list[int]]]:
        """[(thành viên, các tx_id chung)]"""
        ids = list(present)
        return [(g["items"], [ids[t] for t in g["tids"]]) for g in mine_itemsets([present[t] for t in ids], c)[0]]

    m = m.sort_values(["timestamp", "tx_id", "user_id"])
    rows = list(zip(m["timestamp"], m["tx_id"], m["user_id"]))
    whole: dict[int, list[str]] = {}
    for _, t, u in rows:
        whole.setdefault(t, []).append(u)
    used = {(t, u) for users, tids in mine(whole, replace(mcfg, itemsets="closed", max_len=None))
            for t in tids for u in users}
    rows = [x for x in rows if (x[1], x[2]) in used]

    start = r["timestamp"].min() + pd.Timedelta(days=cfg.min_history_days)
    present: dict[int, list[str]] = {}                   # giao dịch -> user đã có mặt tới mốc đang xét
    versions: list[dict] = []
    active: dict[str, dict] = {}
    n, changed = 0, False
    for c in make_cutoffs(r["timestamp"], cfg.mining_freq):
        while n < len(rows) and rows[n][0] <= c:
            present.setdefault(rows[n][1], []).append(rows[n][2])
            n, changed = n + 1, True
        if c < start or not changed:                     # không có gì mới thì nhóm giữ nguyên
            continue
        changed = False
        found = {}
        for users, tids in mine(present, mcfg):
            gid = group_id_of(users)
            found[gid] = {"group_id": gid, "user_ids": list(users), "support": len(tids),
                          "product_ids": sorted({product[t] for t in tids})}
        mt = pd.Timestamp(c).strftime("%Y-%m-%dT00:00:00Z")
        for gid, g in found.items():
            if active.get(gid) != g:
                versions.append({**g, "mined_through": mt})
        for gid in sorted(active.keys() - found.keys()):
            versions.append({**active[gid], "product_ids": [], "support": 0, "mined_through": mt})
        active = found
    return versions


def versions_to_tables(versions: list[dict], reviews: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Chuyển phiên bản nhóm sang schema dài. Truyền `reviews` thì có thêm bảng group_reviews."""
    g, m, p = [], [], []
    for v in versions:
        vid = f"{v['group_id']}@{v['mined_through'][:10]}"
        g.append({"group_id": vid, "snapshot_id": v["mined_through"][:10], "method": "lcm_closed",
                  "size": len(v["user_ids"]), "support": int(v["support"])})
        m += [{"group_id": vid, "user_id": u} for u in v["user_ids"]]
        p += [{"group_id": vid, "product_id": x} for x in v["product_ids"]]
    cols = {"groups": ["group_id", "snapshot_id", "method", "size", "support"],
            "group_members": ["group_id", "user_id"], "group_products": ["group_id", "product_id"]}
    out = {k: pd.DataFrame(rows, columns=cols[k]) for k, rows in
           (("groups", g), ("group_members", m), ("group_products", p))}
    if reviews is not None:
        gr = out["group_members"].merge(out["group_products"], on="group_id").merge(
            reviews[["review_id", "user_id", "product_id", "timestamp"]], on=["user_id", "product_id"])
        seen = gr["timestamp"] <= pd.to_datetime(gr["group_id"].str.split("@").str[1])
        out["group_reviews"] = gr.loc[seen, ["group_id", "review_id"]].reset_index(drop=True)
    return out
