"""
Unit tests for StrategyAnalyzer — Anthropic client is fully mocked.
"""

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from strategy_analyzer import StrategyAnalyzer, _fmt_df


def _make_opt_df():
    return pd.DataFrame(
        {
            "period": [14, 21, 7, 28],
            "sharpe_ratio": [1.25, 0.98, 0.72, 0.61],
            "total_return": [15.2, 12.1, 8.3, 6.9],
            "max_drawdown": [-8.3, -10.1, -12.5, -14.0],
            "win_rate": [55.0, 52.5, 48.0, 46.5],
            "total_trades": [20, 18, 25, 15],
        }
    )


def _make_wf_df():
    dates = pd.date_range("2022-01-01", periods=6, freq="90D")
    return pd.DataFrame(
        {
            "window": [1, 2, 3],
            "train_start": dates[:3],
            "train_end": dates[1:4],
            "test_start": dates[2:5],
            "test_end": dates[3:6],
            "best_period": [14, 14, 21],
            "in_sample_sharpe_ratio": [1.45, 1.32, 1.18],
            "out_sample_sharpe_ratio": [0.87, 0.74, 0.91],
        }
    )


def _mock_stream(chunks):
    """Return a context-manager mock whose text_stream yields the given chunks."""
    stream = MagicMock()
    stream.__enter__ = MagicMock(return_value=stream)
    stream.__exit__ = MagicMock(return_value=False)
    stream.text_stream = iter(chunks)
    return stream


class TestStrategyAnalyzerOutput(unittest.TestCase):

    def _make_analyzer(self, chunks):
        with patch("strategy_analyzer.anthropic.Anthropic") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.stream.return_value = _mock_stream(chunks)
            analyzer = StrategyAnalyzer()
            analyzer.client = mock_client
        return analyzer, mock_client

    def test_yields_text_chunks(self):
        analyzer, mock_client = self._make_analyzer(["Hello", " world", "."])
        mock_client.messages.stream.return_value = _mock_stream(["Hello", " world", "."])
        result = list(analyzer.analyze(_make_opt_df()))
        self.assertEqual(result, ["Hello", " world", "."])

    def test_returns_iterator(self):
        analyzer, mock_client = self._make_analyzer(["chunk"])
        mock_client.messages.stream.return_value = _mock_stream(["chunk"])
        result = analyzer.analyze(_make_opt_df())
        import types
        self.assertIsInstance(result, types.GeneratorType)

    def test_works_without_walk_forward(self):
        analyzer, mock_client = self._make_analyzer(["ok"])
        mock_client.messages.stream.return_value = _mock_stream(["ok"])
        result = list(analyzer.analyze(_make_opt_df()))
        self.assertEqual(result, ["ok"])

    def test_works_with_walk_forward(self):
        analyzer, mock_client = self._make_analyzer(["analysis"])
        mock_client.messages.stream.return_value = _mock_stream(["analysis"])
        result = list(analyzer.analyze(_make_opt_df(), _make_wf_df()))
        self.assertEqual(result, ["analysis"])

    def test_stream_called_once(self):
        analyzer, mock_client = self._make_analyzer(["x"])
        mock_client.messages.stream.return_value = _mock_stream(["x"])
        list(analyzer.analyze(_make_opt_df()))
        mock_client.messages.stream.assert_called_once()

    def test_correct_model_used(self):
        analyzer, mock_client = self._make_analyzer(["x"])
        mock_client.messages.stream.return_value = _mock_stream(["x"])
        list(analyzer.analyze(_make_opt_df()))
        call_kwargs = mock_client.messages.stream.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "claude-opus-4-7")

    def test_adaptive_thinking_enabled(self):
        analyzer, mock_client = self._make_analyzer(["x"])
        mock_client.messages.stream.return_value = _mock_stream(["x"])
        list(analyzer.analyze(_make_opt_df()))
        call_kwargs = mock_client.messages.stream.call_args.kwargs
        self.assertEqual(call_kwargs["thinking"], {"type": "adaptive"})

    def test_system_prompt_has_cache_control(self):
        analyzer, mock_client = self._make_analyzer(["x"])
        mock_client.messages.stream.return_value = _mock_stream(["x"])
        list(analyzer.analyze(_make_opt_df()))
        call_kwargs = mock_client.messages.stream.call_args.kwargs
        system = call_kwargs["system"]
        self.assertIsInstance(system, list)
        self.assertIn("cache_control", system[0])
        self.assertEqual(system[0]["cache_control"]["type"], "ephemeral")


class TestStrategyAnalyzerPrompt(unittest.TestCase):
    """Tests for prompt content without calling the API."""

    def setUp(self):
        with patch("strategy_analyzer.anthropic.Anthropic"):
            self.analyzer = StrategyAnalyzer()

    def test_prompt_contains_strategy_name(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), None, "RSI Mean Reversion", "period", "sharpe_ratio"
        )
        self.assertIn("RSI Mean Reversion", prompt)

    def test_prompt_contains_param_name(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), None, "strategy", "fast_period", "sharpe_ratio"
        )
        self.assertIn("fast_period", prompt)

    def test_prompt_contains_metric(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), None, "strategy", "period", "total_return"
        )
        self.assertIn("total_return", prompt)

    def test_prompt_contains_optimization_header(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), None, "strategy", "period", "sharpe_ratio"
        )
        self.assertIn("OPTIMIZATION RESULTS", prompt)

    def test_prompt_contains_walk_forward_header_when_provided(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), _make_wf_df(), "strategy", "period", "sharpe_ratio"
        )
        self.assertIn("WALK-FORWARD RESULTS", prompt)

    def test_prompt_omits_walk_forward_header_when_absent(self):
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), None, "strategy", "period", "sharpe_ratio"
        )
        self.assertNotIn("WALK-FORWARD RESULTS", prompt)

    def test_prompt_omits_walk_forward_header_for_empty_df(self):
        empty = pd.DataFrame()
        prompt = self.analyzer._build_prompt(
            _make_opt_df(), empty, "strategy", "period", "sharpe_ratio"
        )
        self.assertNotIn("WALK-FORWARD RESULTS", prompt)


class TestFmtDf(unittest.TestCase):

    def test_returns_string(self):
        self.assertIsInstance(_fmt_df(_make_opt_df()), str)

    def test_contains_column_names(self):
        out = _fmt_df(_make_opt_df())
        for col in ["period", "sharpe_ratio", "total_return"]:
            self.assertIn(col, out)

    def test_floats_formatted_to_three_decimal_places(self):
        df = pd.DataFrame({"x": [1.23456]})
        out = _fmt_df(df)
        self.assertIn("1.235", out)


if __name__ == "__main__":
    unittest.main()
