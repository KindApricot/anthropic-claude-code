"""
Example usage of TradingView indicators and backtesting framework
"""

import pandas as pd
import matplotlib.pyplot as plt
from indicators import Indicators
from backtesting import BacktestEngine, Strategy
from data_fetcher import DataFetcher


def example_indicators():
    """Example of using various technical indicators"""
    print("=" * 60)
    print("Example: Technical Indicators")
    print("=" * 60)
    
    # Create sample data
    data = DataFetcher.create_sample_data(num_days=100)
    
    # Calculate indicators
    sma_20 = Indicators.sma(data['close'], period=20)
    ema_20 = Indicators.ema(data['close'], period=20)
    rsi_14 = Indicators.rsi(data['close'], period=14)
    macd_line, signal_line, histogram = Indicators.macd(data['close'])
    upper, middle, lower = Indicators.bollinger_bands(data['close'])
    
    print("\nLast 5 values of each indicator:")
    print(f"\nClose Price:\n{data['close'].tail()}")
    print(f"\nSMA(20):\n{sma_20.tail()}")
    print(f"\nEMA(20):\n{ema_20.tail()}")
    print(f"\nRSI(14):\n{rsi_14.tail()}")
    print(f"\nMACD Line:\n{macd_line.tail()}")
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Price and Moving Averages
    axes[0].plot(data.index, data['close'], label='Close Price', linewidth=2)
    axes[0].plot(data.index, sma_20, label='SMA(20)', alpha=0.7)
    axes[0].plot(data.index, ema_20, label='EMA(20)', alpha=0.7)
    axes[0].fill_between(data.index, lower, upper, alpha=0.2, label='Bollinger Bands')
    axes[0].set_title('Price and Moving Averages')
    axes[0].legend()
    axes[0].grid(True)
    
    # RSI
    axes[1].plot(data.index, rsi_14, label='RSI(14)', color='purple')
    axes[1].axhline(y=70, color='r', linestyle='--', label='Overbought (70)')
    axes[1].axhline(y=30, color='g', linestyle='--', label='Oversold (30)')
    axes[1].set_title('Relative Strength Index')
    axes[1].legend()
    axes[1].grid(True)
    
    # MACD
    axes[2].plot(data.index, macd_line, label='MACD Line', color='blue')
    axes[2].plot(data.index, signal_line, label='Signal Line', color='orange')
    axes[2].bar(data.index, histogram, label='Histogram', alpha=0.3, color='gray')
    axes[2].set_title('MACD Indicator')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('indicators_example.png', dpi=150)
    print("\nChart saved as 'indicators_example.png'")


def example_backtesting():
    """Example of backtesting different strategies"""
    print("\n" + "=" * 60)
    print("Example: Backtesting Strategies")
    print("=" * 60)
    
    # Create sample data with more days for better backtesting
    data = DataFetcher.create_sample_data(num_days=500)
    
    # Initialize backtesting engine
    engine = BacktestEngine(data, initial_capital=10000.0)
    
    strategies = [
        ('MA Crossover', Strategy.simple_ma_crossover, {'fast_period': 10, 'slow_period': 30}),
        ('RSI Strategy', Strategy.rsi_strategy, {'period': 14, 'oversold': 30, 'overbought': 70}),
        ('MACD Strategy', Strategy.macd_strategy, {'fast': 12, 'slow': 26, 'signal': 9}),
        ('Bollinger Bands', Strategy.bollinger_bands_strategy, {'period': 20, 'std_dev': 2})
    ]
    
    results = {}
    
    for name, strategy_func, params in strategies:
        print(f"\n--- Testing {name} ---")
        result = engine.run(strategy_func, **params)
        results[name] = result
        
        print(f"Initial Capital: ${result['initial_capital']:,.2f}")
        print(f"Final Equity: ${result['final_equity']:,.2f}")
        print(f"Total Return: {result['total_return']:.2f}%")
        print(f"Total Trades: {result['total_trades']}")
        print(f"Win Rate: {result['win_rate']:.2f}%")
        print(f"Sharpe Ratio: {result['sharpe_ratio']:.4f}")
        print(f"Max Drawdown: {result['max_drawdown']:.2f}%")
    
    # Plot equity curves
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for name, result in results.items():
        equity_curve = result['equity_curve']
        dates = data.index[:len(equity_curve)]
        ax.plot(dates, equity_curve, label=name, linewidth=2)
    
    ax.axhline(y=10000, color='black', linestyle='--', label='Initial Capital', alpha=0.5)
    ax.set_title('Strategy Performance Comparison')
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity ($)')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('backtest_results.png', dpi=150)
    print("\nBacktest chart saved as 'backtest_results.png'")
    
    # Print summary table
    print("\n" + "=" * 60)
    print("Performance Summary")
    print("=" * 60)
    
    summary_df = pd.DataFrame({
        'Strategy': list(results.keys()),
        'Return (%)': [r['total_return'] for r in results.values()],
        'Sharpe Ratio': [r['sharpe_ratio'] for r in results.values()],
        'Max Drawdown (%)': [r['max_drawdown'] for r in results.values()],
        'Win Rate (%)': [r['win_rate'] for r in results.values()],
        'Total Trades': [r['total_trades'] for r in results.values()]
    })
    
    print(summary_df.to_string(index=False))


def example_real_data():
    """Example using real market data"""
    print("\n" + "=" * 60)
    print("Example: Using Real Market Data")
    print("=" * 60)
    
    try:
        # Fetch real data for Apple stock
        print("\nFetching AAPL data...")
        data = DataFetcher.get_data('AAPL', period='1y')
        
        print(f"Fetched {len(data)} days of data")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        print(f"\nLatest data:\n{data.tail()}")
        
        # Calculate indicators
        rsi = Indicators.rsi(data['close'])
        print(f"\nCurrent RSI: {rsi.iloc[-1]:.2f}")
        
        # Run a simple backtest
        engine = BacktestEngine(data, initial_capital=10000.0)
        results = engine.run(Strategy.rsi_strategy)
        
        print(f"\nBacktest Results on AAPL:")
        print(f"Total Return: {results['total_return']:.2f}%")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.4f}")
        print(f"Total Trades: {results['total_trades']}")
        
    except Exception as e:
        print(f"Error fetching real data: {e}")
        print("Note: Real data fetching requires internet connection")


if __name__ == "__main__":
    # Run examples
    example_indicators()
    example_backtesting()
    example_real_data()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
