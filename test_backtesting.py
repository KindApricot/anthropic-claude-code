"""
Unit tests for backtesting framework
"""

import unittest
import pandas as pd
import numpy as np
from backtesting import BacktestEngine, Strategy
from data_fetcher import DataFetcher


class TestBacktesting(unittest.TestCase):
    """Test cases for backtesting framework"""
    
    def setUp(self):
        """Set up test data"""
        # Create sample data
        self.data = DataFetcher.create_sample_data(num_days=100, start_price=100.0)
        self.initial_capital = 10000.0
    
    def test_backtest_initialization(self):
        """Test backtesting engine initialization"""
        engine = BacktestEngine(self.data, self.initial_capital)
        
        self.assertEqual(engine.initial_capital, self.initial_capital)
        self.assertEqual(engine.capital, self.initial_capital)
        self.assertEqual(engine.position, 0)
        self.assertEqual(len(engine.trades), 0)
    
    def test_simple_strategy_execution(self):
        """Test execution of a simple strategy"""
        engine = BacktestEngine(self.data, self.initial_capital)
        
        # Run MA crossover strategy
        results = engine.run(Strategy.simple_ma_crossover, fast_period=10, slow_period=20)
        
        # Check that results contain expected keys
        self.assertIn('initial_capital', results)
        self.assertIn('final_equity', results)
        self.assertIn('total_return', results)
        self.assertIn('total_trades', results)
        self.assertIn('sharpe_ratio', results)
        self.assertIn('max_drawdown', results)
        self.assertIn('win_rate', results)
        self.assertIn('equity_curve', results)
        self.assertIn('trades', results)
        
        # Check data types
        self.assertIsInstance(results['total_return'], float)
        self.assertIsInstance(results['total_trades'], int)
        self.assertIsInstance(results['equity_curve'], list)
    
    def test_rsi_strategy(self):
        """Test RSI strategy"""
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(Strategy.rsi_strategy, period=14, oversold=30, overbought=70)
        
        # Verify results structure
        self.assertIsInstance(results, dict)
        self.assertGreaterEqual(results['total_trades'], 0)
    
    def test_macd_strategy(self):
        """Test MACD strategy"""
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(Strategy.macd_strategy, fast=12, slow=26, signal=9)
        
        # Verify results structure
        self.assertIsInstance(results, dict)
        self.assertGreaterEqual(results['total_trades'], 0)
    
    def test_bollinger_bands_strategy(self):
        """Test Bollinger Bands strategy"""
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(Strategy.bollinger_bands_strategy, period=20, std_dev=2)
        
        # Verify results structure
        self.assertIsInstance(results, dict)
        self.assertGreaterEqual(results['total_trades'], 0)
    
    def test_equity_curve_length(self):
        """Test that equity curve has correct length"""
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(Strategy.simple_ma_crossover)
        
        # Equity curve should have same length as data
        self.assertEqual(len(results['equity_curve']), len(self.data))
    
    def test_metrics_calculation(self):
        """Test performance metrics calculation"""
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(Strategy.simple_ma_crossover)
        
        # Total return should be calculated correctly
        expected_return = (results['final_equity'] - self.initial_capital) / self.initial_capital * 100
        self.assertAlmostEqual(results['total_return'], expected_return, places=5)
        
        # Win rate should be between 0 and 100
        self.assertGreaterEqual(results['win_rate'], 0)
        self.assertLessEqual(results['win_rate'], 100)
        
        # Max drawdown should be non-positive
        self.assertLessEqual(results['max_drawdown'], 0)
    
    def test_no_trades_scenario(self):
        """Test scenario where no trades are executed"""
        # Create a strategy that never generates signals
        def no_trade_strategy(data):
            return pd.Series(0, index=data.index)
        
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(no_trade_strategy)
        
        # Should have no trades
        self.assertEqual(results['total_trades'], 0)
        
        # Final equity should equal initial capital
        self.assertAlmostEqual(results['final_equity'], self.initial_capital, places=2)
        
        # Total return should be close to 0
        self.assertAlmostEqual(results['total_return'], 0, places=2)
    
    def test_buy_and_hold_strategy(self):
        """Test a simple buy and hold strategy"""
        def buy_and_hold(data):
            signals = pd.Series(0, index=data.index)
            signals.iloc[0] = 1  # Buy on first day
            return signals
        
        engine = BacktestEngine(self.data, self.initial_capital)
        results = engine.run(buy_and_hold)
        
        # Should have at least one trade (buy and final sell)
        self.assertGreaterEqual(results['total_trades'], 1)


class TestStrategy(unittest.TestCase):
    """Test cases for strategy implementations"""
    
    def setUp(self):
        """Set up test data"""
        self.data = DataFetcher.create_sample_data(num_days=100)
    
    def test_ma_crossover_signals(self):
        """Test MA crossover strategy signal generation"""
        signals = Strategy.simple_ma_crossover(self.data, fast_period=10, slow_period=20)
        
        # Signals should be a pandas Series
        self.assertIsInstance(signals, pd.Series)
        
        # Signals should only contain -1, 0, or 1
        unique_signals = signals.unique()
        for signal in unique_signals:
            self.assertIn(signal, [-1, 0, 1])
    
    def test_rsi_strategy_signals(self):
        """Test RSI strategy signal generation"""
        signals = Strategy.rsi_strategy(self.data)
        
        # Signals should be a pandas Series
        self.assertIsInstance(signals, pd.Series)
        
        # Signals should only contain -1, 0, or 1
        unique_signals = signals.unique()
        for signal in unique_signals:
            self.assertIn(signal, [-1, 0, 1])
    
    def test_macd_strategy_signals(self):
        """Test MACD strategy signal generation"""
        signals = Strategy.macd_strategy(self.data)
        
        # Signals should be a pandas Series
        self.assertIsInstance(signals, pd.Series)
        
        # Signals should have same length as data
        self.assertEqual(len(signals), len(self.data))
    
    def test_bollinger_bands_strategy_signals(self):
        """Test Bollinger Bands strategy signal generation"""
        signals = Strategy.bollinger_bands_strategy(self.data)
        
        # Signals should be a pandas Series
        self.assertIsInstance(signals, pd.Series)
        
        # Signals should have same length as data
        self.assertEqual(len(signals), len(self.data))


if __name__ == '__main__':
    unittest.main()
