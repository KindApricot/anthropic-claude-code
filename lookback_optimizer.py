"""
Lookback Period Optimizer
Finds the optimal historical lookback period for a given strategy parameter.
"""

import pandas as pd
import numpy as np
from typing import Callable, Iterable
from backtesting import BacktestEngine


class LookbackOptimizer:
    """
    Scans a range of lookback periods for a strategy parameter and ranks
    them by a chosen performance metric.

    Supports both simple optimization (full dataset) and walk-forward
    analysis (rolling in-sample / out-of-sample windows) to guard
    against curve-fitting.
    """

    VALID_METRICS = {"sharpe_ratio", "total_return", "win_rate", "max_drawdown"}

    def __init__(self, data: pd.DataFrame, initial_capital: float = 10000.0):
        """
        Args:
            data: DataFrame with OHLCV columns (open, high, low, close, volume)
            initial_capital: Starting capital for each backtest run
        """
        self.data = data
        self.initial_capital = initial_capital

    def optimize(
        self,
        strategy: Callable,
        param_name: str,
        param_range: Iterable[int],
        metric: str = "sharpe_ratio",
    ) -> pd.DataFrame:
        """
        Run the strategy for every value in param_range and rank results.

        Args:
            strategy: Strategy function compatible with BacktestEngine.run()
            param_name: Name of the parameter to sweep (e.g. "period")
            param_range: Iterable of integer values to test
            metric: Metric used for ranking. One of sharpe_ratio,
                    total_return, win_rate, max_drawdown

        Returns:
            DataFrame sorted best-first by metric with columns:
            [param_name, sharpe_ratio, total_return, max_drawdown,
             win_rate, total_trades]
        """
        if metric not in self.VALID_METRICS:
            raise ValueError(f"metric must be one of {self.VALID_METRICS}")

        rows = []
        for value in param_range:
            engine = BacktestEngine(self.data, self.initial_capital)
            try:
                result = engine.run(strategy, **{param_name: int(value)})
                rows.append(
                    {
                        param_name: int(value),
                        "sharpe_ratio": result["sharpe_ratio"],
                        "total_return": result["total_return"],
                        "max_drawdown": result["max_drawdown"],
                        "win_rate": result["win_rate"],
                        "total_trades": result["total_trades"],
                    }
                )
            except Exception:
                continue

        if not rows:
            return pd.DataFrame(
                columns=[param_name, "sharpe_ratio", "total_return",
                         "max_drawdown", "win_rate", "total_trades"]
            )

        ascending = metric == "max_drawdown"  # lower drawdown is better
        return (
            pd.DataFrame(rows)
            .sort_values(metric, ascending=ascending)
            .reset_index(drop=True)
        )

    def walk_forward(
        self,
        strategy: Callable,
        param_name: str,
        param_range: Iterable[int],
        metric: str = "sharpe_ratio",
        train_ratio: float = 0.7,
        n_splits: int = 3,
    ) -> pd.DataFrame:
        """
        Rolling walk-forward analysis: optimize on each training window,
        then validate on the subsequent out-of-sample window.

        Args:
            strategy: Strategy function compatible with BacktestEngine.run()
            param_name: Name of the parameter to sweep
            param_range: Iterable of integer values to test
            metric: Metric used for selecting the best in-sample parameter
            train_ratio: Fraction of each window used for training (0–1)
            n_splits: Number of rolling windows

        Returns:
            DataFrame with one row per window containing:
            [window, train_start, train_end, test_start, test_end,
             best_{param_name}, in_sample_{metric}, out_sample_{metric}]
        """
        if metric not in self.VALID_METRICS:
            raise ValueError(f"metric must be one of {self.VALID_METRICS}")
        if not (0 < train_ratio < 1):
            raise ValueError("train_ratio must be between 0 and 1 (exclusive)")
        if n_splits < 1:
            raise ValueError("n_splits must be at least 1")

        param_list = list(param_range)
        n = len(self.data)
        window_size = n // n_splits
        windows = []

        for i in range(n_splits):
            start = i * window_size
            end = start + window_size if i < n_splits - 1 else n
            split = start + int((end - start) * train_ratio)

            train_data = self.data.iloc[start:split]
            test_data = self.data.iloc[split:end]

            # Skip windows too small to be meaningful
            if len(train_data) < max(param_list) or len(test_data) < 2:
                continue

            train_opt = LookbackOptimizer(train_data, self.initial_capital)
            train_results = train_opt.optimize(strategy, param_name, param_list, metric)

            if train_results.empty:
                continue

            best_param = int(train_results.iloc[0][param_name])
            in_sample_value = train_results.iloc[0][metric]

            test_engine = BacktestEngine(test_data, self.initial_capital)
            try:
                test_result = test_engine.run(strategy, **{param_name: best_param})
                out_sample_value = test_result[metric]
            except Exception:
                out_sample_value = float("nan")

            windows.append(
                {
                    "window": i + 1,
                    "train_start": self.data.index[start],
                    "train_end": self.data.index[split - 1],
                    "test_start": self.data.index[split],
                    "test_end": self.data.index[end - 1],
                    f"best_{param_name}": best_param,
                    f"in_sample_{metric}": in_sample_value,
                    f"out_sample_{metric}": out_sample_value,
                }
            )

        return pd.DataFrame(windows)
