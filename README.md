# Trader Behavior Insights

A comprehensive sentiment-based trading analysis system that analyzes the relationship between market sentiment (Fear & Greed Index) and trading performance.

## Overview

This project analyzes 211,224 trades from 32 accounts over a 2-year period (2023-2025), correlating trading behavior with the Fear & Greed Index to identify actionable insights and optimal trading strategies.

## Key Features

- **Correlation Analysis**: Statistical analysis of sentiment vs trading metrics
- **Strategy Backtesting**: Performance evaluation of 3 trading strategies
- **Signal Generation**: 5 different signal strategies with 410+ signals
- **Comprehensive Visualizations**: Executive dashboard and detailed charts
- **Position Sizing**: Dynamic position sizing based on sentiment

## Project Structure

```
├── main.py                      # Main trading system
├── backtest.py                  # Strategy backtesting
├── visualization.py             # Chart generation
├── create_dashboard.py          # Executive dashboard
├── data_loader.py               # Data loading and merging
├── analysis.py                  # Correlation analysis
├── signals.py                   # Trading signal generation
├── position_sizer.py            # Position sizing strategies
├── fear_greed_index.csv         # Fear & Greed Index data
├── historical_data.csv          # Trading data
└── README.md                    # This file
```

## Installation

```bash
# Clone the repository
git clone https://github.com/Tushar76543/Trader-Behavior-Insights.git
cd Trader-Behavior-Insights

# Install required packages
pip install pandas numpy matplotlib seaborn scipy
```

## Usage

### Run Complete Analysis
```bash
python main.py
```

### Run Backtesting
```bash
python backtest.py
```

### Generate Visualizations
```bash
python visualization.py
python create_dashboard.py
```

## Key Findings

### 1. Sentiment-Volume Inverse Relationship
- **Correlation**: -0.277 (p < 0.001)
- Higher sentiment correlates with lower trading volume

### 2. Win Rate Increases with Greed
- Extreme Fear: 34.34% win rate
- Extreme Greed: **47.15% win rate**

### 3. Extreme Greed = Highest Profitability
- **90.32%** of days are profitable during Extreme Greed periods

### 4. Trading Activity Peaks in Fear
- Extreme Fear: 1,426 avg trades/day
- Extreme Greed: 349 avg trades/day

### 5. Best Strategy Performance
- **Greed Optimization**: Sharpe 0.33, Win Rate 87.72%
- **Volatility Sizing**: Highest returns ($12.1M total P&L)

## Strategy Performance

| Strategy | Total P&L | Win Rate | Sharpe Ratio |
|----------|-----------|----------|--------------|
| Contrarian Volume | $11.5M | 75.42% | 0.28 |
| Greed Optimization | $679K | **87.72%** | **0.33** |
| Volatility Sizing | **$12.1M** | 75.42% | 0.24 |

## Visualizations

The project generates 4 high-resolution visualizations:

1. **correlation_heatmap.png** - Pearson correlation analysis
2. **trader_performance_chart.png** - Performance by sentiment regime
3. **pnl_sentiment_chart.png** - 2-year time series analysis
4. **dashboard.png** - Executive overview with 5 key findings

## Data

- **Trading Data**: 211,224 trades from 32 accounts
- **Date Range**: May 2023 - May 2025
- **Daily Records**: 480 trading days
- **Sentiment Data**: 2,644 Fear & Greed Index records

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- scipy

## Output Files

### CSV Files
- `pearson_correlations.csv` - Pearson correlation results
- `spearman_correlations.csv` - Spearman correlation results
- `lagged_correlations.csv` - Lagged correlation analysis
- `generated_signals.csv` - Trading signals (410 signals)

### PNG Files
- `correlation_heatmap.png` (122 KB, 300 DPI)
- `trader_performance_chart.png` (299 KB, 300 DPI)
- `pnl_sentiment_chart.png` (323 KB, 300 DPI)
- `dashboard.png` (740 KB, 300 DPI)

## License

MIT License

## Author

Tushar

## Acknowledgments

- Fear & Greed Index data
- Trading data from 32 accounts
- Statistical analysis using scipy and pandas
