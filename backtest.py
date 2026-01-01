import pandas as pd
import numpy as np
from position_sizer import PositionSizer

class StrategyBacktester:
    """Backtest trading strategies"""
    
    def __init__(self, merged_data):
        self.data = merged_data.copy()
        self.position_sizer = PositionSizer()
        self.results = {}
    
    def backtest_contrarian_volume(self):
        """Backtest Contrarian Volume Strategy"""
        self.data['signal'] = np.where(self.data['value'] < 25, 1, 0)
        self.data['position_size'] = self.data.apply(
            lambda row: self.position_sizer.contrarian_volume_sizing(row['value']), axis=1
        )
        self.data['strategy_pnl'] = self.data['daily_pnl'] * self.data['position_size']
        
        results = {
            'total_pnl': self.data['strategy_pnl'].sum(),
            'avg_daily_pnl': self.data['strategy_pnl'].mean(),
            'win_rate': len(self.data[self.data['strategy_pnl'] > 0]) / len(self.data) * 100,
            'max_drawdown': self.data['strategy_pnl'].min(),
            'sharpe_ratio': self.data['strategy_pnl'].mean() / self.data['strategy_pnl'].std() if self.data['strategy_pnl'].std() > 0 else 0
        }
        
        self.results['contrarian_volume'] = results
        return results
    
    def backtest_greed_optimization(self):
        """Backtest Greed Optimization Strategy"""
        self.data['position_size_greed'] = self.data.apply(
            lambda row: self.position_sizer.greed_optimization_sizing(row['value']), axis=1
        )
        self.data['strategy_pnl_greed'] = self.data['daily_pnl'] * self.data['position_size_greed']
        
        # Only count days with positions
        active_days = self.data[self.data['position_size_greed'] > 0]
        
        if len(active_days) > 0:
            results = {
                'total_pnl': active_days['strategy_pnl_greed'].sum(),
                'avg_daily_pnl': active_days['strategy_pnl_greed'].mean(),
                'win_rate': len(active_days[active_days['strategy_pnl_greed'] > 0]) / len(active_days) * 100,
                'max_drawdown': active_days['strategy_pnl_greed'].min(),
                'trading_days': len(active_days),
                'sharpe_ratio': active_days['strategy_pnl_greed'].mean() / active_days['strategy_pnl_greed'].std() if active_days['strategy_pnl_greed'].std() > 0 else 0
            }
        else:
            results = {'error': 'No trading days'}
        
        self.results['greed_optimization'] = results
        return results
    
    def backtest_volatility_sizing(self):
        """Backtest Volatility-Based Sizing Strategy"""
        self.data['sentiment_volatility'] = self.data['value'].rolling(window=10).std()
        self.data['position_size_vol'] = self.data.apply(
            lambda row: self.position_sizer.volatility_adjusted_sizing(row['sentiment_volatility']), axis=1
        )
        self.data['strategy_pnl_vol'] = self.data['daily_pnl'] * self.data['position_size_vol']
        
        # Remove NaN values
        valid_data = self.data.dropna(subset=['strategy_pnl_vol'])
        
        results = {
            'total_pnl': valid_data['strategy_pnl_vol'].sum(),
            'avg_daily_pnl': valid_data['strategy_pnl_vol'].mean(),
            'win_rate': len(valid_data[valid_data['strategy_pnl_vol'] > 0]) / len(valid_data) * 100,
            'max_drawdown': valid_data['strategy_pnl_vol'].min(),
            'sharpe_ratio': valid_data['strategy_pnl_vol'].mean() / valid_data['strategy_pnl_vol'].std() if valid_data['strategy_pnl_vol'].std() > 0 else 0
        }
        
        self.results['volatility_sizing'] = results
        return results
    
    def compare_strategies(self):
        """Compare all strategies"""
        print("\n" + "="*70)
        print("STRATEGY COMPARISON")
        print("="*70)
        
        for strategy, results in self.results.items():
            print(f"\n{strategy.upper()}:")
            for key, value in results.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.2f}")
                else:
                    print(f"  {key}: {value}")

# Usage
if __name__ == "__main__":
    from data_loader import DataLoader
    
    # Load and merge data
    loader = DataLoader('fear_greed_index.csv', 'historical_data.csv')
    merged_data = loader.get_data()
    
    backtester = StrategyBacktester(merged_data)
    backtester.backtest_contrarian_volume()
    backtester.backtest_greed_optimization()
    backtester.backtest_volatility_sizing()
    backtester.compare_strategies()
