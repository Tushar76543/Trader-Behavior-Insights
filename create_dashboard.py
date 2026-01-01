import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from data_loader import DataLoader
from analysis import CorrelationAnalyzer

# Load data
loader = DataLoader('fear_greed_index.csv', 'historical_data.csv')
merged_data = loader.get_data()

# Run analysis
analyzer = CorrelationAnalyzer(merged_data)
results = analyzer.run_all_analysis()

# Create dashboard figure
fig = plt.figure(figsize=(16, 10))
fig.suptitle('Trader Sentiment Analysis - Executive Dashboard', fontsize=24, fontweight='bold', y=0.98)

# Define colors
colors = {
    'primary': '#2E86AB',
    'success': '#06A77D',
    'warning': '#F77F00',
    'danger': '#D62828',
    'neutral': '#6C757D'
}

# Key Finding 1: Sentiment-Volume Inverse Relationship
ax1 = plt.subplot(3, 3, 1)
ax1.text(0.5, 0.9, 'Finding 1', ha='center', fontsize=14, fontweight='bold', transform=ax1.transAxes)
ax1.text(0.5, 0.65, 'Sentiment-Volume\nInverse Relationship', ha='center', fontsize=12, transform=ax1.transAxes)
ax1.text(0.5, 0.35, 'Correlation: -0.277', ha='center', fontsize=16, fontweight='bold', color=colors['danger'], transform=ax1.transAxes)
ax1.text(0.5, 0.15, 'p < 0.001 (***)', ha='center', fontsize=10, color=colors['danger'], transform=ax1.transAxes)
ax1.axis('off')
rect1 = mpatches.Rectangle((0.05, 0.05), 0.9, 0.9, linewidth=3, edgecolor=colors['danger'], facecolor='none', transform=ax1.transAxes)
ax1.add_patch(rect1)

# Key Finding 2: Win Rate Increases with Greed
ax2 = plt.subplot(3, 3, 2)
regime_stats = results['regime_analysis']
win_rates = [regime_stats['Extreme Fear']['win_rate'], regime_stats['Fear']['win_rate'], 
             regime_stats['Greed']['win_rate'], regime_stats['Extreme Greed']['win_rate']]
ax2.bar(['Extreme\nFear', 'Fear', 'Greed', 'Extreme\nGreed'], win_rates, color=[colors['danger'], colors['warning'], colors['success'], colors['primary']])
ax2.set_ylabel('Win Rate (%)', fontsize=10)
ax2.set_title('Finding 2: Win Rate by Sentiment', fontsize=12, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

# Key Finding 3: Extreme Greed = Highest Profitability
ax3 = plt.subplot(3, 3, 3)
ax3.text(0.5, 0.9, 'Finding 3', ha='center', fontsize=14, fontweight='bold', transform=ax3.transAxes)
ax3.text(0.5, 0.65, 'Extreme Greed\nHighest Profitability', ha='center', fontsize=12, transform=ax3.transAxes)
ax3.text(0.5, 0.35, '90.32%', ha='center', fontsize=20, fontweight='bold', color=colors['success'], transform=ax3.transAxes)
ax3.text(0.5, 0.15, 'Profitable Days', ha='center', fontsize=10, color=colors['success'], transform=ax3.transAxes)
ax3.axis('off')
rect3 = mpatches.Rectangle((0.05, 0.05), 0.9, 0.9, linewidth=3, edgecolor=colors['success'], facecolor='none', transform=ax3.transAxes)
ax3.add_patch(rect3)

# Key Finding 4: Trading Activity Peaks in Fear
ax4 = plt.subplot(3, 3, 4)
trade_counts = [regime_stats['Extreme Fear']['avg_trade_count'], regime_stats['Fear']['avg_trade_count'],
                regime_stats['Greed']['avg_trade_count'], regime_stats['Extreme Greed']['avg_trade_count']]
ax4.bar(['Extreme\nFear', 'Fear', 'Greed', 'Extreme\nGreed'], trade_counts, color=[colors['danger'], colors['warning'], colors['success'], colors['primary']])
ax4.set_ylabel('Avg Trade Count', fontsize=10)
ax4.set_title('Finding 4: Trading Activity by Sentiment', fontsize=12, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)

# Key Finding 5: Strategy Performance Summary
ax5 = plt.subplot(3, 3, 5)
strategies = ['Contrarian\nVolume', 'Greed\nOptimization', 'Volatility\nSizing']
sharpe_ratios = [0.28, 0.33, 0.24]
win_rates_strat = [75.42, 87.72, 75.42]
ax5_twin = ax5.twinx()
bars1 = ax5.bar(np.arange(len(strategies)) - 0.2, sharpe_ratios, 0.4, label='Sharpe Ratio', color=colors['primary'], alpha=0.7)
bars2 = ax5_twin.bar(np.arange(len(strategies)) + 0.2, win_rates_strat, 0.4, label='Win Rate (%)', color=colors['success'], alpha=0.7)
ax5.set_ylabel('Sharpe Ratio', fontsize=10, color=colors['primary'])
ax5_twin.set_ylabel('Win Rate (%)', fontsize=10, color=colors['success'])
ax5.set_xticks(np.arange(len(strategies)))
ax5.set_xticklabels(strategies, fontsize=9)
ax5.set_title('Finding 5: Best Strategy Performance', fontsize=12, fontweight='bold')
ax5.tick_params(axis='y', labelcolor=colors['primary'])
ax5_twin.tick_params(axis='y', labelcolor=colors['success'])
ax5.grid(axis='y', alpha=0.3)

# Summary Statistics Panel
ax6 = plt.subplot(3, 3, 6)
total_pnl = merged_data['daily_pnl'].sum()
avg_daily_pnl = merged_data['daily_pnl'].mean()
total_trades = merged_data['trade_count'].sum()
overall_win_rate = merged_data['win_rate'].mean()

summary_text = f"""
OVERALL STATISTICS
{'='*30}

Total P&L: ${total_pnl:,.0f}
Avg Daily P&L: ${avg_daily_pnl:,.0f}
Total Trades: {total_trades:,.0f}
Avg Win Rate: {overall_win_rate:.1f}%

Trading Days: {len(merged_data)}
Date Range: {merged_data['date'].min().strftime('%Y-%m-%d')}
         to {merged_data['date'].max().strftime('%Y-%m-%d')}
"""
ax6.text(0.1, 0.95, summary_text, ha='left', va='top', fontsize=10, family='monospace', transform=ax6.transAxes)
ax6.axis('off')

# P&L by Sentiment Regime
ax7 = plt.subplot(3, 3, 7)
avg_pnls = [regime_stats['Extreme Fear']['avg_pnl'], regime_stats['Fear']['avg_pnl'],
            regime_stats['Greed']['avg_pnl'], regime_stats['Extreme Greed']['avg_pnl']]
ax7.bar(['Extreme\nFear', 'Fear', 'Greed', 'Extreme\nGreed'], avg_pnls, 
        color=[colors['danger'], colors['warning'], colors['success'], colors['primary']])
ax7.set_ylabel('Avg P&L ($)', fontsize=10)
ax7.set_title('Average P&L by Sentiment Regime', fontsize=12, fontweight='bold')
ax7.grid(axis='y', alpha=0.3)
for i, v in enumerate(avg_pnls):
    ax7.text(i, v + 2000, f'${v:,.0f}', ha='center', fontsize=8)

# Correlation Summary
ax8 = plt.subplot(3, 3, 8)
pearson_results = results['pearson']
top_correlations = pearson_results.nlargest(4, 'Correlation', keep='all')[['Variable', 'Correlation']]
bottom_correlations = pearson_results.nsmallest(4, 'Correlation', keep='all')[['Variable', 'Correlation']]

y_pos = np.arange(len(top_correlations) + len(bottom_correlations))
correlations = list(bottom_correlations['Correlation']) + list(top_correlations['Correlation'])
labels = list(bottom_correlations['Variable']) + list(top_correlations['Variable'])
bar_colors = [colors['danger'] if c < 0 else colors['success'] for c in correlations]

ax8.barh(y_pos, correlations, color=bar_colors, alpha=0.7)
ax8.set_yticks(y_pos)
ax8.set_yticklabels(labels, fontsize=8)
ax8.set_xlabel('Correlation Coefficient', fontsize=10)
ax8.set_title('Top Correlations with Sentiment', fontsize=12, fontweight='bold')
ax8.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax8.grid(axis='x', alpha=0.3)

# Key Insights Text
ax9 = plt.subplot(3, 3, 9)
insights_text = """
KEY INSIGHTS
{'='*30}

✓ Higher sentiment correlates
  with LOWER trading volume

✓ Extreme Greed shows 90%+
  profitable day rate

✓ Win rates improve as
  sentiment increases

✓ Fear periods see 2-3x
  more trading activity

✓ Greed Optimization strategy
  has best risk-adjusted returns
  (Sharpe: 0.33)
"""
ax9.text(0.05, 0.95, insights_text, ha='left', va='top', fontsize=10, transform=ax9.transAxes, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
ax9.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('dashboard.png', dpi=300, bbox_inches='tight')
print("✅ Dashboard created: dashboard.png")
