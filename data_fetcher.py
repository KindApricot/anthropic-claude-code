"""
Data fetching utilities for market data
"""

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional


class DataFetcher:
    """Utility class for fetching market data"""
    
    @staticmethod
    def get_data(symbol: str, 
                 start_date: Optional[str] = None, 
                 end_date: Optional[str] = None, 
                 period: str = "1y",
                 interval: str = "1d") -> pd.DataFrame:
        """
        Fetch historical market data for a symbol
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            period: Period to fetch data (if start_date/end_date not specified)
                   Valid periods: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max
            interval: Data interval
                     Valid intervals: 1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo
            
        Returns:
            DataFrame with OHLCV data
        """
        ticker = yf.Ticker(symbol)
        
        if start_date and end_date:
            data = ticker.history(start=start_date, end=end_date, interval=interval)
        else:
            data = ticker.history(period=period, interval=interval)
        
        # Standardize column names
        data.columns = data.columns.str.lower()
        
        return data
    
    @staticmethod
    def get_multiple_symbols(symbols: list, 
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None,
                            period: str = "1y") -> dict:
        """
        Fetch data for multiple symbols
        
        Args:
            symbols: List of ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            period: Period to fetch data
            
        Returns:
            Dictionary with symbol as key and DataFrame as value
        """
        data_dict = {}
        for symbol in symbols:
            try:
                data_dict[symbol] = DataFetcher.get_data(
                    symbol, start_date, end_date, period
                )
            except Exception as e:
                print(f"Error fetching data for {symbol}: {e}")
        
        return data_dict
    
    @staticmethod
    def create_sample_data(num_days: int = 252, start_price: float = 100.0) -> pd.DataFrame:
        """
        Create sample price data for testing
        
        Args:
            num_days: Number of days of data to generate
            start_price: Starting price
            
        Returns:
            DataFrame with synthetic OHLCV data
        """
        import numpy as np
        
        dates = pd.date_range(end=datetime.now(), periods=num_days, freq='D')
        
        # Generate random walk prices
        returns = np.random.normal(0.0005, 0.02, num_days)
        prices = start_price * (1 + returns).cumprod()
        
        # Generate OHLC data
        data = pd.DataFrame(index=dates)
        data['close'] = prices
        data['open'] = prices * (1 + np.random.normal(0, 0.01, num_days))
        data['high'] = prices * (1 + np.abs(np.random.normal(0, 0.015, num_days)))
        data['low'] = prices * (1 - np.abs(np.random.normal(0, 0.015, num_days)))
        data['volume'] = np.random.randint(1000000, 10000000, num_days)
        
        return data
