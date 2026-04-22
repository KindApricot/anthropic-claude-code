"""
Claude-powered interpreter for backtest and lookback optimization results.
"""

import anthropic
import pandas as pd
from typing import Iterator, Optional

_SYSTEM = """\
You are a quantitative trading analyst. Your job is to interpret backtesting and \
lookback-period optimization results written in plain numbers and turn them into \
clear, actionable insights for a developer or trader.

Key metric definitions:
- sharpe_ratio: annualized risk-adjusted return (higher is better; >1 is good, >2 is strong)
- total_return: cumulative % gain/loss over the test period
- max_drawdown: worst peak-to-trough loss (negative; closer to 0 is better)
- win_rate: % of round-trip trades that were profitable
- total_trades: number of completed round trips (too few = statistically unreliable)

When interpreting results:
1. Lead with the single clearest takeaway.
2. Flag whether the winning parameter is meaningfully better than its neighbours or \
   whether the ranking is essentially noise.
3. If walk-forward data is present, comment on in-sample vs out-of-sample consistency — \
   this is the main signal for whether the result is robust or curve-fitted.
4. Close with one or two concrete next steps.

Be concise. Do not restate the raw numbers back verbatim.\
"""


class StrategyAnalyzer:
    """
    Streams a Claude interpretation of LookbackOptimizer results.

    Usage::

        analyzer = StrategyAnalyzer()
        for chunk in analyzer.analyze(opt_df, wf_df, strategy_name="RSI", param_name="period"):
            print(chunk, end="", flush=True)
    """

    def __init__(self) -> None:
        self.client = anthropic.Anthropic()

    def analyze(
        self,
        optimize_results: pd.DataFrame,
        walk_forward_results: Optional[pd.DataFrame] = None,
        strategy_name: str = "strategy",
        param_name: str = "period",
        metric: str = "sharpe_ratio",
    ) -> Iterator[str]:
        """
        Stream Claude's interpretation of optimization (and optional walk-forward) results.

        Args:
            optimize_results: DataFrame returned by LookbackOptimizer.optimize()
            walk_forward_results: Optional DataFrame from LookbackOptimizer.walk_forward()
            strategy_name: Human-readable strategy label (used in the prompt)
            param_name: Name of the parameter that was swept (e.g. "period")
            metric: Metric used for ranking (shown in the prompt for context)

        Yields:
            Text chunks from the streaming response.
        """
        user_content = self._build_prompt(
            optimize_results, walk_forward_results, strategy_name, param_name, metric
        )

        with self.client.messages.stream(
            model="claude-opus-4-7",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_content}],
        ) as stream:
            for text in stream.text_stream:
                yield text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        optimize_results: pd.DataFrame,
        walk_forward_results: Optional[pd.DataFrame],
        strategy_name: str,
        param_name: str,
        metric: str,
    ) -> str:
        parts = [
            f"Interpret these results for **{strategy_name}** "
            f"(parameter swept: `{param_name}`, ranked by `{metric}`).\n",
            "OPTIMIZATION RESULTS:",
            _fmt_df(optimize_results),
        ]

        if walk_forward_results is not None and not walk_forward_results.empty:
            parts += ["\nWALK-FORWARD RESULTS:", _fmt_df(walk_forward_results)]

        return "\n".join(parts)


def _fmt_df(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format="{:.3f}".format)
