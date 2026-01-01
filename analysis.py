import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

class CorrelationAnalyzer:
    """Analyze correlations between sentiment and trading metrics"""
    
    def __init__(self, merged_data):
        """Initialize with merged dataset"""
        self.data = merged_data.dropna()
        self.results = {}
        
    def pearson_correlation(self):
        """Calculate Pearson correlation coefficients"""
        variables = {
            'Daily P&L': 'daily_pnl',
            'Average P&L per Trade': 'avg_pnl',
            'Trade Count': 'trade_count',
            'Total Volume (USD)': 'total_volume',
            'Average Trade Size': 'avg_trade_size',
            'Win Rate (%)': 'win_rate',
            'Winning Trades': 'winning_trades',
            'Losing Trades': 'losing_trades'
        }
        
        results = []
        for name, col in variables.items():
            r, p_value = pearsonr(self.data['value'], self.data[col])
            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "NS"
            results.append({
                'Variable': name,
                'Correlation': r,
                'P-value': p_value,
                'Significance': sig
            })
        
        self.results['pearson'] = pd.DataFrame(results)
        return self.results['pearson']
    
    def spearman_correlation(self):
        """Calculate Spearman correlation coefficients"""
        variables = {
            'Daily P&L': 'daily_pnl',
            'Average P&L per Trade': 'avg_pnl',
            'Trade Count': 'trade_count',
            'Total Volume (USD)': 'total_volume',
            'Average Trade Size': 'avg_trade_size',
            'Win Rate (%)': 'win_rate',
            'Winning Trades': 'winning_trades',
            'Losing Trades': 'losing_trades'
        }
        
        results = []
        for name, col in variables.items():
            rho, p_value = spearmanr(self.data['value'], self.data[col])
            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "NS"
            results.append({
                'Variable': name,
                'Correlation': rho,
                'P-value': p_value,
                'Significance': sig
            })
        
        self.results['spearman'] = pd.DataFrame(results)
        return self.results['spearman']
    
    def sentiment_regime_analysis(self):
        """Analyze performance by sentiment regime"""
        self.data['sentiment_category'] = pd.cut(
            self.data['value'],
            bins=[0, 25, 50, 75, 100],
            labels=['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'],
            include_lowest=True
        )
        
        analysis = {}
        for sentiment in ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']:
            subset = self.data[self.data['sentiment_category'] == sentiment]
            if len(subset) > 0:
                analysis[sentiment] = {
                    'count': len(subset),
                    'avg_pnl': subset['daily_pnl'].mean(),
                    'median_pnl': subset['daily_pnl'].median(),
                    'std_pnl': subset['daily_pnl'].std(),
                    'win_rate': subset['win_rate'].mean(),
                    'profitable_days': len(subset[subset['daily_pnl'] > 0]) / len(subset) * 100,
                    'avg_trade_count': subset['trade_count'].mean(),
                    'avg_volume': subset['total_volume'].mean()
                }
        
        self.results['regime_analysis'] = analysis
        return analysis
    
    def lagged_correlation(self, max_lag=7):
        """Calculate lagged correlations"""
        results = []
        
        for lag in range(1, max_lag + 1):
            if lag < len(self.data):
                r, p = pearsonr(
                    self.data['value'].iloc[:-lag],
                    self.data['daily_pnl'].iloc[lag:]
                )
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"
                results.append({
                    'Lag (days)': lag,
                    'Correlation': r,
                    'P-value': p,
                    'Significant': 'Yes' if p < 0.05 else 'No'
                })
        
        self.results['lagged'] = pd.DataFrame(results)
        return self.results['lagged']
    
    def volatility_analysis(self):
        """Analyze volatility impact on performance"""
        self.data['pnl_volatility'] = self.data['daily_pnl'].rolling(window=10).std()
        self.data['sentiment_volatility'] = self.data['value'].rolling(window=10).std()
        
        vol_data = self.data.dropna()
        
        r_vol, p_vol = pearsonr(vol_data['value'], vol_data['pnl_volatility'])
        
        self.data['sentiment_vol_category'] = pd.cut(
            self.data['sentiment_volatility'],
            bins=3,
            labels=['Low Vol', 'Medium Vol', 'High Vol']
        )
        
        vol_analysis = {}
        for vol_cat in ['Low Vol', 'Medium Vol', 'High Vol']:
            subset = self.data[self.data['sentiment_vol_category'] == vol_cat]
            if len(subset) > 0:
                vol_analysis[vol_cat] = {
                    'avg_pnl': subset['daily_pnl'].mean(),
                    'win_rate': subset['win_rate'].mean(),
                    'profitable_days': len(subset[subset['daily_pnl'] > 0]) / len(subset) * 100
                }
        
        self.results['volatility'] = {
            'correlation': r_vol,
            'p_value': p_vol,
            'analysis': vol_analysis
        }
        
        return self.results['volatility']
    
    def extreme_events_analysis(self):
        """Analyze extreme fear and greed events"""
        extreme_fear = self.data[self.data['value'] <= 25]
        extreme_greed = self.data[self.data['value'] >= 75]
        
        events = {
            'extreme_fear': {
                'count': len(extreme_fear),
                'avg_pnl': extreme_fear['daily_pnl'].mean() if len(extreme_fear) > 0 else 0,
                'profitable_rate': len(extreme_fear[extreme_fear['daily_pnl'] > 0]) / len(extreme_fear) * 100 if len(extreme_fear) > 0 else 0,
                'win_rate': extreme_fear['win_rate'].mean() if len(extreme_fear) > 0 else 0
            },
            'extreme_greed': {
                'count': len(extreme_greed),
                'avg_pnl': extreme_greed['daily_pnl'].mean() if len(extreme_greed) > 0 else 0,
                'profitable_rate': len(extreme_greed[extreme_greed['daily_pnl'] > 0]) / len(extreme_greed) * 100 if len(extreme_greed) > 0 else 0,
                'win_rate': extreme_greed['win_rate'].mean() if len(extreme_greed) > 0 else 0
            }
        }
        
        self.results['extreme_events'] = events
        return events
    
    def run_all_analysis(self):
        """Run all analysis and return results"""
        print("Running correlation analysis...")
        self.pearson_correlation()
        self.spearman_correlation()
        self.sentiment_regime_analysis()
        self.lagged_correlation()
        self.volatility_analysis()
        self.extreme_events_analysis()
        
        return self.results
