"""
TradingView Indicators Implementation
Provides common technical indicators used in TradingView
"""

import numpy as np
import pandas as pd


class Indicators:
    """Collection of technical indicators commonly used in TradingView"""
    
    @staticmethod
    def sma(data, period=20):
        """
        Simple Moving Average (SMA)
        
        Args:
            data: Price data (pandas Series or numpy array)
            period: Number of periods for the moving average
            
        Returns:
            pandas Series with SMA values
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data, period=20):
        """
        Exponential Moving Average (EMA)
        
        Args:
            data: Price data (pandas Series or numpy array)
            period: Number of periods for the moving average
            
        Returns:
            pandas Series with EMA values
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data, period=14):
        """
        Relative Strength Index (RSI)
        
        Args:
            data: Price data (pandas Series or numpy array)
            period: Number of periods for RSI calculation
            
        Returns:
            pandas Series with RSI values (0-100)
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def macd(data, fast=12, slow=26, signal=9):
        """
        Moving Average Convergence Divergence (MACD)
        
        Args:
            data: Price data (pandas Series or numpy array)
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            tuple: (MACD line, Signal line, Histogram)
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(data, period=20, std_dev=2):
        """
        Bollinger Bands
        
        Args:
            data: Price data (pandas Series or numpy array)
            period: Number of periods for moving average
            std_dev: Number of standard deviations for bands
            
        Returns:
            tuple: (Upper band, Middle band, Lower band)
        """
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        
        middle_band = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        
        upper_band = middle_band + (std * std_dev)
        lower_band = middle_band - (std * std_dev)
        
        return upper_band, middle_band, lower_band
    
    @staticmethod
    def atr(high, low, close, period=14):
        """
        Average True Range (ATR)
        
        Args:
            high: High prices (pandas Series or numpy array)
            low: Low prices (pandas Series or numpy array)
            close: Close prices (pandas Series or numpy array)
            period: Number of periods for ATR calculation
            
        Returns:
            pandas Series with ATR values
        """
        if isinstance(high, np.ndarray):
            high = pd.Series(high)
        if isinstance(low, np.ndarray):
            low = pd.Series(low)
        if isinstance(close, np.ndarray):
            close = pd.Series(close)
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr
    
    @staticmethod
    def stochastic(high, low, close, k_period=14, d_period=3):
        """
        Stochastic Oscillator
        
        Args:
            high: High prices (pandas Series or numpy array)
            low: Low prices (pandas Series or numpy array)
            close: Close prices (pandas Series or numpy array)
            k_period: %K period
            d_period: %D period (smoothing)
            
        Returns:
            tuple: (%K line, %D line)
        """
        if isinstance(high, np.ndarray):
            high = pd.Series(high)
        if isinstance(low, np.ndarray):
            low = pd.Series(low)
        if isinstance(close, np.ndarray):
            close = pd.Series(close)
        
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        
        k_line = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_line = k_line.rolling(window=d_period).mean()
        
        return k_line, d_line
    
    @staticmethod
    def adx(high, low, close, period=14):
        """
        Average Directional Index (ADX)
        
        Args:
            high: High prices (pandas Series or numpy array)
            low: Low prices (pandas Series or numpy array)
            close: Close prices (pandas Series or numpy array)
            period: Number of periods for ADX calculation
            
        Returns:
            pandas Series with ADX values
        """
        if isinstance(high, np.ndarray):
            high = pd.Series(high)
        if isinstance(low, np.ndarray):
            low = pd.Series(low)
        if isinstance(close, np.ndarray):
            close = pd.Series(close)
        
        # Calculate +DM and -DM
        high_diff = high.diff()
        low_diff = -low.diff()
        
        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
        
        # Calculate ATR
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        # Calculate +DI and -DI
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
        
        # Calculate DX and ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        
        return adx
