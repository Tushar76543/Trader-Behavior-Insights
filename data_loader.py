import pandas as pd
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Load and prepare Fear & Greed and trading data"""
    
    def __init__(self, fear_greed_path, trading_data_path):
        """Initialize data loader with file paths"""
        self.fear_greed_path = fear_greed_path
        self.trading_data_path = trading_data_path
        self.fear_greed = None
        self.trading_data = None
        self.merged_data = None
        
    def load_fear_greed(self):
        """Load and prepare Fear & Greed Index data"""
        logger.info("Loading Fear & Greed Index...")
        self.fear_greed = pd.read_csv(self.fear_greed_path)
        
        # Convert date column
        self.fear_greed['date'] = pd.to_datetime(self.fear_greed['date'])
        self.fear_greed = self.fear_greed.sort_values('date')
        
        logger.info(f"Loaded {len(self.fear_greed)} Fear & Greed records")
        logger.info(f"Date range: {self.fear_greed['date'].min()} to {self.fear_greed['date'].max()}")
        
        return self.fear_greed
    
    def load_trading_data(self):
        """Load and prepare Hyperliquid trading data"""
        logger.info("Loading trading data...")
        self.trading_data = pd.read_csv(self.trading_data_path)
        
        # Convert timestamp
        self.trading_data['Timestamp IST'] = pd.to_datetime(
            self.trading_data['Timestamp IST'], 
            format='%d-%m-%Y %H:%M'
        )
        self.trading_data['trade_date'] = pd.to_datetime(
            self.trading_data['Timestamp IST'].dt.date
        )
        
        logger.info(f"Loaded {len(self.trading_data)} trades")
        logger.info(f"Date range: {self.trading_data['Timestamp IST'].min()} to {self.trading_data['Timestamp IST'].max()}")
        logger.info(f"Unique accounts: {self.trading_data['Account'].nunique()}")
        
        return self.trading_data
    
    def aggregate_daily_trades(self):
        """Aggregate trading data to daily level"""
        logger.info("Aggregating trading data to daily level...")
        
        daily_trades = self.trading_data.groupby('trade_date').agg({
            'Closed PnL': ['sum', 'mean', 'std', 'count'],
            'Size USD': ['sum', 'mean'],
            'Account': 'nunique'
        }).reset_index()
        
        daily_trades.columns = [
            'date', 'daily_pnl', 'avg_pnl', 'std_pnl', 'trade_count',
            'total_volume', 'avg_trade_size', 'num_accounts'
        ]
        
        # Calculate win/loss statistics
        daily_stats = []
        for date in self.trading_data['trade_date'].unique():
            daily_df = self.trading_data[self.trading_data['trade_date'] == date]
            winning = len(daily_df[daily_df['Closed PnL'] > 0])
            losing = len(daily_df[daily_df['Closed PnL'] < 0])
            total = len(daily_df)
            win_rate = winning / total * 100 if total > 0 else 0
            
            daily_stats.append({
                'date': date,
                'winning_trades': winning,
                'losing_trades': losing,
                'win_rate': win_rate
            })
        
        daily_trade_stats = pd.DataFrame(daily_stats)
        daily_trades = daily_trades.merge(daily_trade_stats, on='date', how='left')
        
        logger.info(f"Aggregated to {len(daily_trades)} daily records")
        return daily_trades
    
    def merge_datasets(self):
        """Merge trading data with Fear & Greed Index"""
        logger.info("Merging datasets...")
        
        daily_trades = self.aggregate_daily_trades()
        
        self.merged_data = pd.merge_asof(
            daily_trades.sort_values('date'),
            self.fear_greed.sort_values('date'),
            left_on='date',
            right_on='date',
            direction='nearest'
        )
        
        logger.info(f"Merged dataset shape: {self.merged_data.shape}")
        logger.info(f"Missing values:\n{self.merged_data.isnull().sum()}")
        
        return self.merged_data
    
    def get_data(self):
        """Load all data and return merged dataset"""
        self.load_fear_greed()
        self.load_trading_data()
        return self.merge_datasets()
