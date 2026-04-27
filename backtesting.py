"""
Backtesting Framework for Trading Strategies
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional


class BacktestEngine:
    """
    Backtesting engine for trading strategies
    """
    
    def __init__(self, data: pd.DataFrame, initial_capital: float = 10000.0):
        """
        Initialize the backtesting engine
        
        Args:
            data: DataFrame with OHLCV data (must have columns: open, high, low, close, volume)
            initial_capital: Starting capital for backtesting
        """
        self.data = data.copy()
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position = 0
        self.trades = []
        self.equity_curve = []
        
    def run(self, strategy_func, **strategy_params) -> Dict:
        """
        Run backtest with a given strategy
        
        Args:
            strategy_func: Function that takes data and returns buy/sell signals
            **strategy_params: Additional parameters for the strategy
            
        Returns:
            Dictionary with backtest results and performance metrics
        """
        # Generate signals from strategy
        signals = strategy_func(self.data, **strategy_params)
        
        # Reset state
        self.capital = self.initial_capital
        self.position = 0
        self.trades = []
        self.equity_curve = []
        
        # Run through each bar
        for i in range(len(self.data)):
            price = self.data['close'].iloc[i]
            signal = signals.iloc[i] if i < len(signals) else 0
            
            # Calculate current equity
            equity = self.capital + (self.position * price)
            self.equity_curve.append(equity)
            
            # Execute trades based on signals
            if signal == 1 and self.position == 0:  # Buy signal
                shares = self.capital // price
                if shares > 0:
                    cost = shares * price
                    self.capital -= cost
                    self.position = shares
                    self.trades.append({
                        'type': 'BUY',
                        'date': self.data.index[i],
                        'price': price,
                        'shares': shares,
                        'cost': cost
                    })
                    
            elif signal == -1 and self.position > 0:  # Sell signal
                revenue = self.position * price
                self.capital += revenue
                self.trades.append({
                    'type': 'SELL',
                    'date': self.data.index[i],
                    'price': price,
                    'shares': self.position,
                    'revenue': revenue
                })
                self.position = 0
        
        # Close any remaining position
        if self.position > 0:
            final_price = self.data['close'].iloc[-1]
            revenue = self.position * final_price
            self.capital += revenue
            self.trades.append({
                'type': 'SELL',
                'date': self.data.index[-1],
                'price': final_price,
                'shares': self.position,
                'revenue': revenue
            })
            self.position = 0
        
        # Calculate performance metrics
        return self._calculate_metrics()
    
    def _calculate_metrics(self) -> Dict:
        """
        Calculate performance metrics for the backtest
        
        Returns:
            Dictionary with various performance metrics
        """
        final_equity = self.equity_curve[-1] if self.equity_curve else self.initial_capital
        total_return = (final_equity - self.initial_capital) / self.initial_capital * 100
        
        # Calculate returns for each period
        equity_series = pd.Series(self.equity_curve)
        returns = equity_series.pct_change().dropna()
        
        # Calculate metrics
        metrics = {
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_return': total_return,
            'total_trades': len(self.trades),
            'equity_curve': self.equity_curve,
            'trades': self.trades
        }
        
        if len(returns) > 0:
            metrics['sharpe_ratio'] = self._calculate_sharpe_ratio(returns)
            metrics['max_drawdown'] = self._calculate_max_drawdown(equity_series)
            metrics['win_rate'] = self._calculate_win_rate()
            metrics['avg_return'] = returns.mean() * 100
            metrics['volatility'] = returns.std() * 100
        else:
            metrics['sharpe_ratio'] = 0
            metrics['max_drawdown'] = 0
            metrics['win_rate'] = 0
            metrics['avg_return'] = 0
            metrics['volatility'] = 0
        
        return metrics
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """
        Calculate Sharpe Ratio
        
        Args:
            returns: Series of returns
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Sharpe ratio
        """
        if returns.std() == 0:
            return 0
        
        # Annualized Sharpe ratio (assuming daily returns)
        excess_returns = returns - (risk_free_rate / 252)
        sharpe = np.sqrt(252) * excess_returns.mean() / returns.std()
        return sharpe
    
    def _calculate_max_drawdown(self, equity: pd.Series) -> float:
        """
        Calculate maximum drawdown
        
        Args:
            equity: Series of equity values
            
        Returns:
            Maximum drawdown as percentage
        """
        rolling_max = equity.expanding().max()
        drawdown = (equity - rolling_max) / rolling_max * 100
        return drawdown.min()
    
    def _calculate_win_rate(self) -> float:
        """
        Calculate win rate (percentage of profitable trades)
        
        Returns:
            Win rate as percentage
        """
        if len(self.trades) < 2:
            return 0
        
        wins = 0
        for i in range(1, len(self.trades), 2):
            if i < len(self.trades):
                buy_trade = self.trades[i-1]
                sell_trade = self.trades[i]
                if sell_trade['revenue'] > buy_trade['cost']:
                    wins += 1
        
        total_trades = len(self.trades) // 2
        return (wins / total_trades * 100) if total_trades > 0 else 0


class Strategy:
    """Base class for trading strategies"""
    
    @staticmethod
    def simple_ma_crossover(data: pd.DataFrame, fast_period: int = 10, slow_period: int = 30) -> pd.Series:
        """
        Simple Moving Average Crossover Strategy
        
        Args:
            data: DataFrame with price data
            fast_period: Period for fast moving average
            slow_period: Period for slow moving average
            
        Returns:
            Series with trading signals (1 = buy, -1 = sell, 0 = hold)
        """
        from indicators import Indicators
        
        fast_ma = Indicators.sma(data['close'], fast_period)
        slow_ma = Indicators.sma(data['close'], slow_period)
        
        signals = pd.Series(0, index=data.index)
        signals[fast_ma > slow_ma] = 1
        signals[fast_ma < slow_ma] = -1
        
        # Generate buy/sell signals on crossover
        signals = signals.diff()
        signals[signals > 0] = 1  # Buy signal
        signals[signals < 0] = -1  # Sell signal
        signals[signals.isna()] = 0
        
        return signals
    
    @staticmethod
    def rsi_strategy(data: pd.DataFrame, period: int = 14, oversold: int = 30, overbought: int = 70) -> pd.Series:
        """
        RSI-based Strategy
        
        Args:
            data: DataFrame with price data
            period: RSI period
            oversold: Oversold threshold
            overbought: Overbought threshold
            
        Returns:
            Series with trading signals (1 = buy, -1 = sell, 0 = hold)
        """
        from indicators import Indicators
        
        rsi = Indicators.rsi(data['close'], period)
        
        signals = pd.Series(0, index=data.index)
        
        # Buy when RSI crosses above oversold
        buy_signal = (rsi > oversold) & (rsi.shift(1) <= oversold)
        signals[buy_signal] = 1
        
        # Sell when RSI crosses below overbought
        sell_signal = (rsi < overbought) & (rsi.shift(1) >= overbought)
        signals[sell_signal] = -1
        
        return signals
    
    @staticmethod
    def macd_strategy(data: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
        """
        MACD-based Strategy
        
        Args:
            data: DataFrame with price data
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            Series with trading signals (1 = buy, -1 = sell, 0 = hold)
        """
        from indicators import Indicators
        
        macd_line, signal_line, histogram = Indicators.macd(data['close'], fast, slow, signal)
        
        signals = pd.Series(0, index=data.index)
        
        # Buy when MACD crosses above signal line
        buy_signal = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
        signals[buy_signal] = 1
        
        # Sell when MACD crosses below signal line
        sell_signal = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))
        signals[sell_signal] = -1
        
        return signals
    
    @staticmethod
    def bollinger_bands_strategy(data: pd.DataFrame, period: int = 20, std_dev: int = 2) -> pd.Series:
        """
        Bollinger Bands Strategy
        
        Args:
            data: DataFrame with price data
            period: Period for moving average
            std_dev: Standard deviation multiplier
            
        Returns:
            Series with trading signals (1 = buy, -1 = sell, 0 = hold)
        """
        from indicators import Indicators
        
        upper, middle, lower = Indicators.bollinger_bands(data['close'], period, std_dev)
        
        signals = pd.Series(0, index=data.index)
        
        # Buy when price crosses below lower band
        buy_signal = (data['close'] < lower) & (data['close'].shift(1) >= lower.shift(1))
        signals[buy_signal] = 1
        
        # Sell when price crosses above upper band
        sell_signal = (data['close'] > upper) & (data['close'].shift(1) <= upper.shift(1))
        signals[sell_signal] = -1
        
        return signals
