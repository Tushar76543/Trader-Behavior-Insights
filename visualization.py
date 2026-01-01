import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

class Visualizer:
    """Create analysis visualizations"""
    
    def __init__(self, merged_data, analysis_results):
        self.data = merged_data
        self.results = analysis_results
    
    def plot_correlation_heatmap(self, save_path='correlation_heatmap.png'):
        """Plot correlation heatmap"""
        variables = ['daily_pnl', 'avg_pnl', 'trade_count', 'total_volume', 
                     'avg_trade_size', 'win_rate', 'winning_trades', 'losing_trades']
        
        corr_matrix = self.data[variables + ['value']].corr()['value'].drop('value')
        
        plt.figure(figsize=(14, 6))
        plt.barh(range(len(corr_matrix)), corr_matrix.values, color=['red' if x < 0 else 'blue' for x in corr_matrix.values])
        plt.yticks(range(len(corr_matrix)), corr_matrix.index)
        plt.xlabel('Correlation Coefficient')
        plt.title('Pearson Correlation: Sentiment vs Trading Metrics')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved: {save_path}")
    
    def plot_sentiment_performance(self, save_path='sentiment_performance.png'):
        """Plot performance by sentiment category"""
        self.data['sentiment_category'] = pd.cut(
            self.data['value'],
            bins=[0, 25, 50, 75, 100],
            labels=['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'],
            include_lowest=True
        )
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # P&L by sentiment
        axes[0, 0].boxplot([self.data[self.data['sentiment_category'] == cat]['daily_pnl'].dropna() 
                            for cat in ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']])
        axes[0, 0].set_xticklabels(['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'])
        axes[0, 0].set_ylabel('Daily P&L ($)')
        axes[0, 0].set_title('P&L Distribution by Sentiment')
        
        # Win rate by sentiment
        win_rates = [self.data[self.data['sentiment_category'] == cat]['win_rate'].mean() 
                     for cat in ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']]
        axes[0, 1].bar(['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'], win_rates, color='skyblue')
        axes[0, 1].set_ylabel('Win Rate (%)')
        axes[0, 1].set_title('Win Rate by Sentiment')
        
        # Trade count by sentiment
        trade_counts = [self.data[self.data['sentiment_category'] == cat]['trade_count'].mean() 
                        for cat in ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']]
        axes[1, 0].bar(['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'], trade_counts, color='lightgreen')
        axes[1, 0].set_ylabel('Average Trade Count')
        axes[1, 0].set_title('Trading Activity by Sentiment')
        
        # Profitable days by sentiment
        profitable_rates = [len(self.data[(self.data['sentiment_category'] == cat) & (self.data['daily_pnl'] > 0)]) / 
                           len(self.data[self.data['sentiment_category'] == cat]) * 100
                           for cat in ['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed']]
        axes[1, 1].bar(['Extreme Fear', 'Fear', 'Greed', 'Extreme Greed'], profitable_rates, color='lightcoral')
        axes[1, 1].set_ylabel('Profitable Days (%)')
        axes[1, 1].set_title('Success Rate by Sentiment')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved: {save_path}")
    
    def plot_time_series(self, save_path='time_series.png'):
        """Plot time series of P&L and sentiment"""
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        ax1.plot(self.data['date'], self.data['daily_pnl'], 'b-', label='Daily P&L', marker='o', markersize=4)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Daily P&L ($)', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        
        ax2 = ax1.twinx()
        ax2.plot(self.data['date'], self.data['value'], 'r-', label='Sentiment Index', marker='s', markersize=4)
        ax2.set_ylabel('Fear & Greed Index', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        
        plt.title('Daily P&L vs Market Sentiment Over Time')
        fig.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved: {save_path}")

# Usage
if __name__ == "__main__":
    from data_loader import DataLoader
    from analysis import CorrelationAnalyzer
    
    # Load and merge data
    loader = DataLoader('fear_greed_index.csv', 'historical_data.csv')
    merged_data = loader.get_data()
    
    # Run analysis to get results
    analyzer = CorrelationAnalyzer(merged_data)
    results = analyzer.run_all_analysis()
    
    visualizer = Visualizer(merged_data, results)
    visualizer.plot_correlation_heatmap()
    visualizer.plot_sentiment_performance()
    visualizer.plot_time_series()
