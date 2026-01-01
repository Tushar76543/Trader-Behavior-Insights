import pandas as pd
import numpy as np
from data_loader import DataLoader
from analysis import CorrelationAnalyzer
from signals import SignalGenerator
from position_sizer import PositionSizer
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TraderSentimentTradingSystem:
    """Complete sentiment-based trading system"""
    
    def __init__(self, fear_greed_path, trading_data_path, base_position_size=1.0):
        """Initialize the complete system"""
        logger.info("Initializing Trader Sentiment Trading System...")
        
        # Load data
        loader = DataLoader(fear_greed_path, trading_data_path)
        self.merged_data = loader.get_data()
        
        # Initialize components
        self.analyzer = CorrelationAnalyzer(self.merged_data)
        self.signal_generator = SignalGenerator(self.merged_data)
        self.position_sizer = PositionSizer(base_position_size)
        
        # Results storage
        self.analysis_results = {}
        self.all_signals = []
        
    def run_analysis(self):
        """Run complete analysis"""
        logger.info("\n" + "="*70)
        logger.info("RUNNING CORRELATION ANALYSIS")
        logger.info("="*70)
        
        self.analysis_results = self.analyzer.run_all_analysis()
        
        # Print Pearson correlation results
        logger.info("\nPearson Correlation Results:")
        logger.info(self.analysis_results['pearson'].to_string())
        
        # Print sentiment regime analysis
        logger.info("\nSentiment Regime Analysis:")
        for regime, stats in self.analysis_results['regime_analysis'].items():
            logger.info(f"\n{regime}:")
            for key, val in stats.items():
                logger.info(f"  {key}: {val:.2f}" if isinstance(val, float) else f"  {key}: {val}")
        
        return self.analysis_results
    
    def generate_signals(self):
        """Generate all trading signals"""
        logger.info("\n" + "="*70)
        logger.info("GENERATING TRADING SIGNALS")
        logger.info("="*70)
        
        self.all_signals = self.signal_generator.generate_all_signals()
        
        logger.info(f"Total signals generated: {len(self.all_signals)}")
        
        # Group by strategy
        strategies = {}
        for signal in self.all_signals:
            strategy = signal['strategy']
            if strategy not in strategies:
                strategies[strategy] = []
            strategies[strategy].append(signal)
        
        for strategy, signals in strategies.items():
            logger.info(f"{strategy}: {len(signals)} signals")
        
        return self.all_signals
    
    def daily_trading_check(self, date):
        """Run daily trading system check"""
        date = pd.to_datetime(date)
        logger.info(f"\n{'='*70}")
        logger.info(f"DAILY CHECK: {date.date()}")
        logger.info(f"{'='*70}")
        
        # Get current sentiment
        current_row = self.merged_data[self.merged_data['date'] == date]
        if current_row.empty:
            logger.warning(f"No data for {date}")
            return None
        
        row = current_row.iloc[0]
        
        logger.info(f"Sentiment Index: {row['value']:.0f}")
        logger.info(f"Classification: {row['classification']}")
        logger.info(f"Daily P&L: ${row['daily_pnl']:,.2f}")
        logger.info(f"Trade Count: {row['trade_count']:.0f}")
        logger.info(f"Win Rate: {row['win_rate']:.1f}%")
        
        # Get signals for this date
        daily_signals = self.signal_generator.get_signals_for_date(date)
        
        logger.info(f"\nActive Signals: {len(daily_signals)}")
        for signal in daily_signals:
            logger.info(f"  - {signal['strategy']}: {signal['signal_type'].value}")
            logger.info(f"    Confidence: {signal.get('confidence', 'N/A')}")
            logger.info(f"    Reason: {signal.get('reason', 'N/A')}")
            
            # Calculate position size
            position_size = self.position_sizer.contrarian_volume_sizing(row['value'])
            logger.info(f"    Position Size Multiplier: {position_size:.2f}x")
        
        return {
            'date': date,
            'sentiment_value': row['value'],
            'daily_pnl': row['daily_pnl'],
            'signals': daily_signals
        }
    
    def backtest_period(self, start_date, end_date):
        """Backtest strategies over a period"""
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        period_data = self.merged_data[
            (self.merged_data['date'] >= start_date) & 
            (self.merged_data['date'] <= end_date)
        ]
        
        logger.info(f"\n{'='*70}")
        logger.info(f"BACKTEST: {start_date.date()} to {end_date.date()}")
        logger.info(f"{'='*70}")
        logger.info(f"Trading Days: {len(period_data)}")
        logger.info(f"Total P&L: ${period_data['daily_pnl'].sum():,.2f}")
        logger.info(f"Avg Daily P&L: ${period_data['daily_pnl'].mean():,.2f}")
        logger.info(f"Win Rate: {(len(period_data[period_data['daily_pnl'] > 0]) / len(period_data) * 100):.1f}%")
        
        return period_data
    
    def save_results(self):
        """Save analysis and signals to CSV files"""
        logger.info("\nSaving results...")
        
        # Save correlations
        self.analysis_results['pearson'].to_csv('pearson_correlations.csv', index=False)
        self.analysis_results['spearman'].to_csv('spearman_correlations.csv', index=False)
        self.analysis_results['lagged'].to_csv('lagged_correlations.csv', index=False)
        
        # Save signals
        signals_df = pd.DataFrame(self.all_signals)
        signals_df.to_csv('generated_signals.csv', index=False)
        
        logger.info("Results saved successfully!")
    
    def run_complete_system(self):
        """Run the complete system"""
        logger.info("\n" + "="*70)
        logger.info("COMPLETE TRADER SENTIMENT TRADING SYSTEM")
        logger.info("="*70)
        
        # Run analysis
        self.run_analysis()
        
        # Generate signals
        self.generate_signals()
        
        # Run daily check for recent date
        recent_date = self.merged_data['date'].max()
        self.daily_trading_check(recent_date)
        
        # Save results
        self.save_results()
        
        logger.info("\n" + "="*70)
        logger.info("SYSTEM COMPLETE")
        logger.info("="*70)

# Usage
if __name__ == "__main__":
    system = TraderSentimentTradingSystem(
        fear_greed_path='fear_greed_index.csv',
        trading_data_path='historical_data.csv',
        base_position_size=1.0
    )
    
    system.run_complete_system()
