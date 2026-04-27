"""
Unit tests for technical indicators
"""

import unittest
import numpy as np
import pandas as pd
from indicators import Indicators


class TestIndicators(unittest.TestCase):
    """Test cases for technical indicators"""
    
    def setUp(self):
        """Set up test data"""
        # Create sample price data
        self.prices = pd.Series([100, 102, 101, 103, 105, 104, 106, 108, 107, 109,
                                110, 109, 111, 113, 112, 114, 116, 115, 117, 119])
        self.high = pd.Series([101, 103, 102, 104, 106, 105, 107, 109, 108, 110,
                              111, 110, 112, 114, 113, 115, 117, 116, 118, 120])
        self.low = pd.Series([99, 101, 100, 102, 104, 103, 105, 107, 106, 108,
                             109, 108, 110, 112, 111, 113, 115, 114, 116, 118])
        self.close = self.prices
    
    def test_sma(self):
        """Test Simple Moving Average"""
        sma = Indicators.sma(self.prices, period=5)
        
        # SMA should return a pandas Series
        self.assertIsInstance(sma, pd.Series)
        
        # First 4 values should be NaN (not enough data)
        self.assertTrue(pd.isna(sma.iloc[0]))
        self.assertTrue(pd.isna(sma.iloc[3]))
        
        # 5th value should be the average of first 5 prices
        expected = (100 + 102 + 101 + 103 + 105) / 5
        self.assertAlmostEqual(sma.iloc[4], expected, places=2)
    
    def test_ema(self):
        """Test Exponential Moving Average"""
        ema = Indicators.ema(self.prices, period=5)
        
        # EMA should return a pandas Series
        self.assertIsInstance(ema, pd.Series)
        
        # EMA should have values for all data points
        self.assertFalse(pd.isna(ema.iloc[-1]))
        
        # EMA should be responsive to recent prices
        self.assertGreater(ema.iloc[-1], ema.iloc[0])
    
    def test_rsi(self):
        """Test Relative Strength Index"""
        rsi = Indicators.rsi(self.prices, period=14)
        
        # RSI should return a pandas Series
        self.assertIsInstance(rsi, pd.Series)
        
        # RSI values should be between 0 and 100
        valid_rsi = rsi.dropna()
        self.assertTrue((valid_rsi >= 0).all())
        self.assertTrue((valid_rsi <= 100).all())
    
    def test_macd(self):
        """Test MACD indicator"""
        macd_line, signal_line, histogram = Indicators.macd(self.prices)
        
        # All outputs should be pandas Series
        self.assertIsInstance(macd_line, pd.Series)
        self.assertIsInstance(signal_line, pd.Series)
        self.assertIsInstance(histogram, pd.Series)
        
        # Histogram should be the difference between MACD and signal
        diff = macd_line - signal_line
        valid_indices = ~pd.isna(diff) & ~pd.isna(histogram)
        np.testing.assert_array_almost_equal(
            histogram[valid_indices].values,
            diff[valid_indices].values,
            decimal=5
        )
    
    def test_bollinger_bands(self):
        """Test Bollinger Bands"""
        upper, middle, lower = Indicators.bollinger_bands(self.prices, period=10)
        
        # All outputs should be pandas Series
        self.assertIsInstance(upper, pd.Series)
        self.assertIsInstance(middle, pd.Series)
        self.assertIsInstance(lower, pd.Series)
        
        # Middle band should be SMA
        sma = Indicators.sma(self.prices, period=10)
        valid_indices = ~pd.isna(middle) & ~pd.isna(sma)
        np.testing.assert_array_almost_equal(
            middle[valid_indices].values,
            sma[valid_indices].values,
            decimal=5
        )
        
        # Upper band should be above lower band
        valid_indices = ~pd.isna(upper) & ~pd.isna(lower)
        self.assertTrue((upper[valid_indices] > lower[valid_indices]).all())
    
    def test_atr(self):
        """Test Average True Range"""
        atr = Indicators.atr(self.high, self.low, self.close, period=14)
        
        # ATR should return a pandas Series
        self.assertIsInstance(atr, pd.Series)
        
        # ATR should be positive
        valid_atr = atr.dropna()
        self.assertTrue((valid_atr > 0).all())
    
    def test_stochastic(self):
        """Test Stochastic Oscillator"""
        k_line, d_line = Indicators.stochastic(self.high, self.low, self.close)
        
        # Both outputs should be pandas Series
        self.assertIsInstance(k_line, pd.Series)
        self.assertIsInstance(d_line, pd.Series)
        
        # Values should be between 0 and 100
        valid_k = k_line.dropna()
        self.assertTrue((valid_k >= 0).all())
        self.assertTrue((valid_k <= 100).all())
    
    def test_adx(self):
        """Test Average Directional Index"""
        adx = Indicators.adx(self.high, self.low, self.close, period=14)
        
        # ADX should return a pandas Series
        self.assertIsInstance(adx, pd.Series)
        
        # ADX should be positive
        valid_adx = adx.dropna()
        if len(valid_adx) > 0:
            self.assertTrue((valid_adx >= 0).all())
    
    def test_numpy_array_input(self):
        """Test that indicators work with numpy arrays"""
        prices_array = self.prices.values
        
        sma = Indicators.sma(prices_array, period=5)
        self.assertIsInstance(sma, pd.Series)
        
        rsi = Indicators.rsi(prices_array, period=14)
        self.assertIsInstance(rsi, pd.Series)


if __name__ == '__main__':
    unittest.main()
