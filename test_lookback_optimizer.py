"""
Unit tests for LookbackOptimizer
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime
from backtesting import Strategy
from lookback_optimizer import LookbackOptimizer


def _make_data(num_days: int = 200, start_price: float = 100.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=datetime(2024, 1, 1), periods=num_days, freq="D")
    returns = rng.normal(0.0005, 0.02, num_days)
    prices = start_price * (1 + returns).cumprod()
    df = pd.DataFrame(index=dates)
    df["close"] = prices
    df["open"] = prices * (1 + rng.normal(0, 0.01, num_days))
    df["high"] = prices * (1 + np.abs(rng.normal(0, 0.015, num_days)))
    df["low"] = prices * (1 - np.abs(rng.normal(0, 0.015, num_days)))
    df["volume"] = rng.integers(1_000_000, 10_000_000, num_days)
    return df


class TestLookbackOptimizerOptimize(unittest.TestCase):

    def setUp(self):
        self.data = _make_data(num_days=200)
        self.optimizer = LookbackOptimizer(self.data, initial_capital=10000.0)
        self.param_range = range(5, 25, 5)  # [5, 10, 15, 20]

    def test_returns_dataframe(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range
        )
        self.assertIsInstance(results, pd.DataFrame)

    def test_row_count_matches_param_range(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range
        )
        self.assertEqual(len(results), len(list(self.param_range)))

    def test_expected_columns_present(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range
        )
        for col in ["period", "sharpe_ratio", "total_return", "max_drawdown",
                    "win_rate", "total_trades"]:
            self.assertIn(col, results.columns)

    def test_default_metric_sorted_descending(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range, metric="sharpe_ratio"
        )
        sharpes = results["sharpe_ratio"].tolist()
        self.assertEqual(sharpes, sorted(sharpes, reverse=True))

    def test_total_return_metric_sorted_descending(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range, metric="total_return"
        )
        returns = results["total_return"].tolist()
        self.assertEqual(returns, sorted(returns, reverse=True))

    def test_max_drawdown_metric_sorted_ascending(self):
        # Lower drawdown (less negative) is better → ascending sort
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range, metric="max_drawdown"
        )
        drawdowns = results["max_drawdown"].tolist()
        self.assertEqual(drawdowns, sorted(drawdowns))

    def test_param_values_preserved(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", self.param_range
        )
        self.assertEqual(sorted(results["period"].tolist()), sorted(self.param_range))

    def test_invalid_metric_raises(self):
        with self.assertRaises(ValueError):
            self.optimizer.optimize(
                Strategy.rsi_strategy, "period", self.param_range, metric="invalid"
            )

    def test_empty_param_range_returns_empty_dataframe(self):
        results = self.optimizer.optimize(
            Strategy.rsi_strategy, "period", []
        )
        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(len(results), 0)

    def test_works_with_ma_crossover_strategy(self):
        results = self.optimizer.optimize(
            Strategy.simple_ma_crossover, "fast_period", range(5, 20, 5)
        )
        self.assertFalse(results.empty)
        self.assertIn("fast_period", results.columns)


class TestLookbackOptimizerWalkForward(unittest.TestCase):

    def setUp(self):
        self.data = _make_data(num_days=300)
        self.optimizer = LookbackOptimizer(self.data, initial_capital=10000.0)
        self.param_range = range(5, 25, 5)

    def test_returns_dataframe(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range
        )
        self.assertIsInstance(results, pd.DataFrame)

    def test_row_count_equals_n_splits(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range, n_splits=3
        )
        self.assertEqual(len(results), 3)

    def test_expected_columns_present(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range
        )
        for col in ["window", "train_start", "train_end", "test_start", "test_end",
                    "best_period", "in_sample_sharpe_ratio", "out_sample_sharpe_ratio"]:
            self.assertIn(col, results.columns)

    def test_best_param_within_range(self):
        param_list = list(self.param_range)
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", param_list
        )
        for val in results["best_period"]:
            self.assertIn(val, param_list)

    def test_window_numbers_sequential(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range, n_splits=3
        )
        self.assertEqual(results["window"].tolist(), [1, 2, 3])

    def test_invalid_metric_raises(self):
        with self.assertRaises(ValueError):
            self.optimizer.walk_forward(
                Strategy.rsi_strategy, "period", self.param_range, metric="bad"
            )

    def test_invalid_train_ratio_raises(self):
        with self.assertRaises(ValueError):
            self.optimizer.walk_forward(
                Strategy.rsi_strategy, "period", self.param_range, train_ratio=1.5
            )

    def test_invalid_n_splits_raises(self):
        with self.assertRaises(ValueError):
            self.optimizer.walk_forward(
                Strategy.rsi_strategy, "period", self.param_range, n_splits=0
            )

    def test_single_split(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range, n_splits=1
        )
        self.assertEqual(len(results), 1)

    def test_train_end_before_test_start(self):
        results = self.optimizer.walk_forward(
            Strategy.rsi_strategy, "period", self.param_range
        )
        for _, row in results.iterrows():
            self.assertLess(row["train_end"], row["test_start"])


if __name__ == "__main__":
    unittest.main()
