# TradingView Indicators and Backtesting Strategies

A comprehensive Python library for implementing TradingView-style technical indicators and backtesting trading strategies.

## Features

### Technical Indicators
- **Simple Moving Average (SMA)** - Trend following indicator
- **Exponential Moving Average (EMA)** - Weighted moving average
- **Relative Strength Index (RSI)** - Momentum oscillator
- **MACD** - Moving Average Convergence Divergence
- **Bollinger Bands** - Volatility indicator
- **Average True Range (ATR)** - Volatility measure
- **Stochastic Oscillator** - Momentum indicator
- **Average Directional Index (ADX)** - Trend strength indicator

### Backtesting Framework
- Flexible backtesting engine
- Multiple built-in strategies
- Performance metrics (Sharpe Ratio, Max Drawdown, Win Rate)
- Equity curve visualization
- Trade history tracking

### Built-in Strategies
1. **MA Crossover** - Simple and exponential moving average crossover
2. **RSI Strategy** - Overbought/oversold trading
3. **MACD Strategy** - MACD line and signal line crossover
4. **Bollinger Bands Strategy** - Band breakout trading

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Using Technical Indicators

```python
from indicators import Indicators
from data_fetcher import DataFetcher

# Fetch or create data
data = DataFetcher.get_data('AAPL', period='1y')

# Calculate indicators
sma = Indicators.sma(data['close'], period=20)
rsi = Indicators.rsi(data['close'], period=14)
macd_line, signal_line, histogram = Indicators.macd(data['close'])
upper, middle, lower = Indicators.bollinger_bands(data['close'])

print(f"Current RSI: {rsi.iloc[-1]:.2f}")
print(f"Current MACD: {macd_line.iloc[-1]:.2f}")
```

### Backtesting a Strategy

```python
from backtesting import BacktestEngine, Strategy
from data_fetcher import DataFetcher

# Get market data
data = DataFetcher.get_data('AAPL', period='1y')

# Initialize backtesting engine
engine = BacktestEngine(data, initial_capital=10000.0)

# Run backtest with RSI strategy
results = engine.run(Strategy.rsi_strategy, period=14, oversold=30, overbought=70)

# Print results
print(f"Total Return: {results['total_return']:.2f}%")
print(f"Sharpe Ratio: {results['sharpe_ratio']:.4f}")
print(f"Max Drawdown: {results['max_drawdown']:.2f}%")
print(f"Win Rate: {results['win_rate']:.2f}%")
print(f"Total Trades: {results['total_trades']}")
```

### Creating Custom Strategies

```python
import pandas as pd
from indicators import Indicators

def custom_strategy(data, **params):
    """
    Custom trading strategy
    Returns: Series with signals (1=buy, -1=sell, 0=hold)
    """
    # Calculate indicators
    rsi = Indicators.rsi(data['close'], period=14)
    sma_fast = Indicators.sma(data['close'], period=10)
    sma_slow = Indicators.sma(data['close'], period=30)
    
    # Generate signals
    signals = pd.Series(0, index=data.index)
    
    # Buy when RSI oversold and fast MA crosses above slow MA
    buy_condition = (rsi < 30) & (sma_fast > sma_slow)
    signals[buy_condition] = 1
    
    # Sell when RSI overbought
    sell_condition = rsi > 70
    signals[sell_condition] = -1
    
    return signals

# Run backtest with custom strategy
results = engine.run(custom_strategy)
```

## Project Structure

```
.
├── indicators.py          # Technical indicator implementations
├── backtesting.py        # Backtesting engine and strategies
├── data_fetcher.py       # Data fetching utilities
├── example_usage.py      # Example usage and demonstrations
├── test_indicators.py    # Unit tests for indicators
├── test_backtesting.py   # Unit tests for backtesting
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Running Examples

```bash
python example_usage.py
```

This will:
1. Demonstrate all technical indicators with visualizations
2. Run backtests on multiple strategies
3. Compare strategy performance
4. Generate charts saved as PNG files

## Running Tests

```bash
# Run all tests
python -m unittest discover -s . -p "test_*.py"

# Run specific test files
python test_indicators.py
python test_backtesting.py
```

## API Reference

### Indicators Class

#### `sma(data, period=20)`
Calculate Simple Moving Average

#### `ema(data, period=20)`
Calculate Exponential Moving Average

#### `rsi(data, period=14)`
Calculate Relative Strength Index (0-100)

#### `macd(data, fast=12, slow=26, signal=9)`
Calculate MACD indicator
Returns: (MACD line, Signal line, Histogram)

#### `bollinger_bands(data, period=20, std_dev=2)`
Calculate Bollinger Bands
Returns: (Upper band, Middle band, Lower band)

#### `atr(high, low, close, period=14)`
Calculate Average True Range

#### `stochastic(high, low, close, k_period=14, d_period=3)`
Calculate Stochastic Oscillator
Returns: (%K line, %D line)

#### `adx(high, low, close, period=14)`
Calculate Average Directional Index

### BacktestEngine Class

#### `__init__(data, initial_capital=10000.0)`
Initialize backtesting engine

#### `run(strategy_func, **strategy_params)`
Run backtest with given strategy
Returns: Dictionary with performance metrics

### DataFetcher Class

#### `get_data(symbol, start_date=None, end_date=None, period='1y', interval='1d')`
Fetch historical market data

#### `create_sample_data(num_days=252, start_price=100.0)`
Generate synthetic data for testing

## Performance Metrics

The backtesting engine calculates the following metrics:

- **Total Return** - Percentage gain/loss
- **Sharpe Ratio** - Risk-adjusted return
- **Max Drawdown** - Largest peak-to-trough decline
- **Win Rate** - Percentage of profitable trades
- **Average Return** - Average return per period
- **Volatility** - Standard deviation of returns
- **Total Trades** - Number of trades executed

## Dependencies

- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- yfinance >= 0.2.0
- ta-lib >= 0.4.0

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Disclaimer

This software is for educational purposes only. Do not use it for actual trading without proper testing and risk management. Past performance does not guarantee future results.
