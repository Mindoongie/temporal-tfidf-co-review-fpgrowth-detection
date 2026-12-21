"""
P1: chia tập, metric, đặc trưng hành vi, mô hình baseline và kiểm rò rỉ.
"""

import os
import sys
import unittest
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.data.mock import make_mock
from src.data.temporal_split import (
    assign_snapshot_cutoff,
    temporal_train_val_test_split,
    verify_no_leakage,
)
from src.eval.metrics import bootstrap_compare, compute_all_metrics, precision_recall_at_k, find_best_threshold
from src.behavior.behavior_features import FEATURES, behavior_features
from src.data.leakcheck import (LeakageError, check_future_invariance, check_label_invariance,
                                check_order_invariance)
from src.eval.baseline import feature_importance, predict_baseline, train_baseline


def generate_mock_data(n_reviews, seed=42):
    r = make_mock(n_users=n_reviews // 2, n_products=30, n_reviews=n_reviews, n_groups=3, seed=seed)["reviews"]
    return r.astype({"label": int, "rating": int})


class TestTemporalSplit(unittest.TestCase):
    def test_strict_boundary_alignment_and_no_leakage(self):
        # Tạo dữ liệu có nhiều review trùng ngày để kiểm chứng ranh giới ngày/snapshot không bị cắt đôi
        base = datetime(2020, 1, 1)
        rows = []
        rid = 0
        for week in range(20):
            ts = base + timedelta(days=week * 7)
            for _ in range(10):
                rows.append({
                    'review_id': f'r_{rid}',
                    'user_id': f'u_{rid % 15}',
                    'product_id': f'p_{rid % 5}',
                    'rating': (rid % 5) + 1,
                    'text': 'sample review text for testing',
                    'timestamp': ts,
                    'label': int(rid % 7 == 0),
                })
                rid += 1
        df = pd.DataFrame(rows)

        train_df, val_df, test_df, info = temporal_train_val_test_split(
            df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
            snapshot_freq='W', align_boundary=True,
        )
        self.assertTrue(verify_no_leakage(train_df, val_df, test_df, strict_boundary=True))
        self.assertLess(train_df['timestamp'].max(), val_df['timestamp'].min())
        self.assertLess(val_df['timestamp'].max(), test_df['timestamp'].min())
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))

    def test_verify_no_leakage_catches_timestamp_and_id_leaks(self):
        df = generate_mock_data(n_reviews=300, seed=7)
        train_df, val_df, test_df, _ = temporal_train_val_test_split(df)
        self.assertTrue(verify_no_leakage(train_df, val_df, test_df))

        # Cố tình tiêm lỗi rò rỉ timestamp
        bad_val = val_df.copy()
        bad_val.iloc[0, bad_val.columns.get_loc('timestamp')] = train_df['timestamp'].min()
        self.assertFalse(verify_no_leakage(train_df, bad_val, test_df))

        # Cố tình tiêm lỗi trùng review_id
        bad_test = test_df.copy()
        bad_test.iloc[0, bad_test.columns.get_loc('review_id')] = val_df['review_id'].iloc[0]
        self.assertFalse(verify_no_leakage(train_df, val_df, bad_test))


class TestMetrics(unittest.TestCase):
    def test_precision_recall_at_k_and_k_gt_n(self):
        y_true = np.array([1, 0, 1, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.7, 0.2, 0.1])

        p2, r2 = precision_recall_at_k(y_true, y_prob, k=2)
        self.assertAlmostEqual(p2, 0.5)
        self.assertAlmostEqual(r2, 0.5)

        p3, r3 = precision_recall_at_k(y_true, y_prob, k=3)
        self.assertAlmostEqual(p3, 2 / 3)
        self.assertAlmostEqual(r3, 1.0)

        # K > N phải trả NaN thay vì âm thầm cắt K
        with self.assertWarns(RuntimeWarning):
            metrics = compute_all_metrics(y_true, y_prob, k_values=[2, 10], tune_threshold=True)
        self.assertAlmostEqual(metrics['precision@2'], 0.5)
        self.assertTrue(np.isnan(metrics['precision@10']))
        self.assertIn('best_threshold', metrics)

    def test_ties_do_not_depend_on_row_order(self):
        y, s = np.r_[np.ones(10), np.zeros(90)], np.full(100, 0.5)      # mọi điểm bằng nhau = đoán bừa
        for label in (y, y[::-1]):
            p, r = precision_recall_at_k(label, s, k=20)
            self.assertAlmostEqual(p, 0.1)
            self.assertAlmostEqual(r, 0.2)
        # 1 review đứng đầu chắc chắn, 1 suất còn lại chia cho 4 review bằng điểm (1 bị lọc)
        p, _ = precision_recall_at_k(np.array([0, 1, 0, 1, 0, 0]), np.array([.5, .9, .5, .5, .5, .1]), k=2)
        self.assertAlmostEqual(p, (1 + 1 / 4) / 2)

    def test_threshold_must_be_asked_for(self):
        y, s = np.array([1, 0, 1, 0]), np.array([0.9, 0.4, 0.6, 0.1])
        m = compute_all_metrics(y, s, k_values=[2])
        self.assertFalse({"best_threshold", "f1_binary"} & set(m))
        with self.assertRaises(ValueError):
            compute_all_metrics(y, s, k_values=[2], threshold=0.5, tune_threshold=True)

    def test_no_threshold_tuning_on_test(self):
        y_true = np.array([1, 0, 1, 0])
        y_prob = np.array([0.9, 0.4, 0.6, 0.1])
        metrics = compute_all_metrics(y_true, y_prob, k_values=[2], threshold=0.5, tune_threshold=False)
        self.assertNotIn('best_threshold', metrics)
        self.assertAlmostEqual(metrics['f1_binary'], 1.0)

    def test_single_class_edge_case(self):
        y_true = np.array([0, 0, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4])
        metrics = compute_all_metrics(y_true, y_prob, k_values=[2])
        self.assertTrue(np.isnan(metrics['auc_roc']))
        self.assertTrue(np.isnan(metrics['average_precision']))


class TestBootstrap(unittest.TestCase):
    def test_matches_sklearn_with_ties_and_weights(self):
        from sklearn.metrics import average_precision_score, roc_auc_score

        from src.eval.metrics import _Ranked
        rng = np.random.default_rng(0)
        y, w = rng.integers(0, 2, 500), rng.integers(0, 4, 500).astype(float)
        score = np.round(rng.random(500) + 0.3 * y, 1)          # làm tròn để có nhiều điểm bằng nhau
        ap, auc = _Ranked(y, score)(w)
        self.assertAlmostEqual(ap, average_precision_score(y, score, sample_weight=w), places=10)
        self.assertAlmostEqual(auc, roc_auc_score(y, score, sample_weight=w), places=10)

    def test_interval_and_paired_difference(self):
        rng = np.random.default_rng(1)
        y = (rng.random(3000) < 0.2).astype(int)
        good, noise = y + rng.normal(0, 1, 3000), rng.random(3000)
        t = bootstrap_compare(y, {"noise": noise, "good": good, "same": noise}, groups=rng.integers(0, 900, 3000),
                              baseline="noise", n_boot=200).set_index("model")
        self.assertTrue((t["ap_lo"] < t["ap"]).all() and (t["ap"] < t["ap_hi"]).all())
        self.assertGreater(t.loc["good", "dap_lo"], 0)
        self.assertEqual(tuple(t.loc["same", ["dap", "dap_lo", "dap_hi"]]), (0, 0, 0))

        u = bootstrap_compare(y, {"noise": noise, "good": good}, groups=np.arange(3000), n_boot=50,
                              baseline={"noise": "good"}).set_index("model")     # mốc so sánh riêng từng mô hình
        self.assertLess(u.loc["noise", "dap"], 0)
        self.assertTrue(np.isnan(u.loc["good", "dap"]))


def _brute_force(r):
    """Định nghĩa đặc trưng viết lại theo cách chậm nhưng hiển nhiên, để đối chiếu với bản gộp nhóm."""
    day, rows = r["timestamp"], []
    for x in r.itertuples():
        end = x.timestamp + pd.Timedelta(days=6 - x.timestamp.dayofweek)
        seen = r[day <= end]
        u, p = seen[seen["user_id"] == x.user_id], seen[seen["product_id"] == x.product_id]
        uo, po = u[u["review_id"] != x.review_id]["rating"], p[p["review_id"] != x.review_id]["rating"]
        before = u.loc[u["timestamp"] < x.timestamp, "timestamp"]
        rows.append({
            "review_id": x.review_id, "beh_n_reviews": len(u), "prd_n_reviews": len(p),
            "beh_is_first_day": float(before.empty), "beh_is_single": float(len(u) == 1),
            "beh_days_since_first": (x.timestamp - u["timestamp"].min()).days,
            "beh_days_since_prev": (x.timestamp - before.max()).days if len(before) else np.nan,
            "beh_n_same_day": (u["timestamp"] == x.timestamp).sum(),
            "beh_max_per_day": u["timestamp"].value_counts().max(),
            "beh_mean_rating_others": uo.mean(), "beh_std_rating_others": uo.std(),
            "beh_pct_extreme_others": uo.isin([1, 5]).mean() if len(uo) else np.nan,
            "prd_mean_rating_others": po.mean(), "prd_std_rating_others": po.std(),
            "prd_pct_extreme_others": po.isin([1, 5]).mean() if len(po) else np.nan,
            "prd_rating_dev": x.rating - po.mean(), "beh_rating_dev_user": x.rating - uo.mean(),
            "prd_age_days": (x.timestamp - p["timestamp"].min()).days})
    return pd.DataFrame(rows)


class TestBehaviorFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ít user và dồn lịch lại 10 lần để có nhiều review cùng user, cùng ngày
        cls.r = make_mock(n_users=80, n_products=12, n_reviews=600, n_groups=3, seed=5)["reviews"]
        t0 = cls.r["timestamp"].min()
        cls.r["timestamp"] = t0 + pd.to_timedelta((cls.r["timestamp"] - t0).dt.days // 10, unit="D")
        cls.f = behavior_features(cls.r)

    def test_matches_slow_definition(self):
        r = self.r.astype({"rating": float, "user_id": object, "product_id": object, "review_id": object})
        slow = _brute_force(r)
        self.assertEqual(list(self.f.columns), ["review_id"] + list(FEATURES))
        self.assertGreater(self.f["beh_n_same_day"].max(), 1)
        for c in slow.columns.drop("review_id"):
            np.testing.assert_allclose(self.f[c], slow[c].astype(float), atol=1e-4, err_msg=c)

    def test_no_leak(self):
        sundays = pd.date_range(self.r["timestamp"].min(), self.r["timestamp"].max(), freq="W-SUN")
        check_future_invariance(behavior_features, self.r, [sundays[len(sundays) // 2], sundays[-5]])
        check_label_invariance(behavior_features, self.r)
        check_order_invariance(behavior_features, self.r)

    def test_order_check_catches_tie_breaking_by_id(self):
        def leaky(r):
            s = r.sort_values(["user_id", "timestamp", "review_id"])
            return s[["review_id"]].assign(beh_rank=s.groupby("user_id").cumcount())
        with self.assertRaises(LeakageError):
            check_order_invariance(leaky, self.r)

    def test_new_user_and_restaurant_have_missing_history(self):
        r = pd.DataFrame({"review_id": ["a"], "user_id": ["u"], "product_id": ["p"], "rating": [5],
                          "timestamp": [pd.Timestamp("2014-01-01")]})
        f = behavior_features(r).iloc[0]
        self.assertEqual((f["beh_is_single"], f["beh_is_first_day"], f["prd_n_reviews"]), (1, 1, 1))
        self.assertTrue(f[["beh_mean_rating_others", "beh_days_since_prev", "prd_rating_dev"]].isna().all())

    def test_both_models_accept_missing_values(self):
        X, y = self.f.drop(columns="review_id"), self.r["label"].to_numpy(dtype=int)
        self.assertTrue(X.isna().any().any())
        for kind in ("lightgbm", "logistic_regression"):
            m = train_baseline(X, y, kind, {"n_estimators": 30} if kind == "lightgbm" else None)
            self.assertGreater(compute_all_metrics(y, predict_baseline(m, X), k_values=[50])["auc_roc"], 0.5)
            self.assertIn("beh_n_reviews", feature_importance(m).index)


if __name__ == '__main__':
    unittest.main()
