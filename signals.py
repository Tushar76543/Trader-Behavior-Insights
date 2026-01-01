import pandas as pd
import numpy as np
from datetime import timedelta
from enum import Enum

class SignalType(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    REDUCE_EXPOSURE = "REDUCE_EXPOSURE"
    INCREASE_EXPOSURE = "INCREASE_EXPOSURE"

class SignalGenerator:
    """Generate trading signals from sentiment data"""
    
    def __init__(self, merged_data):
        """Initialize with merged data"""
        self.data = merged_data.sort_values('date')
        self.signals = []
        
    def contrarian_volume_signal(self, fear_threshold=25):
        """
        Generate contrarian volume signals
        When fear index drops below threshold, buy signal
        """
        signals = []
        for idx, row in self.data.iterrows():
            if pd.isna(row['value']):
                continue
            
            if row['value'] < fear_threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.BUY,
                    'strategy': 'CONTRARIAN_VOLUME',
                    'sentiment_value': row['value'],
                    'reason': f'Extreme Fear detected (index: {row["value"]})',
                    'position_size_multiplier': 2.0,
                    'confidence': 'HIGH'
                })
        
        return signals
    
    def greed_optimization_signal(self, greed_threshold=75):
        """
        Generate greed optimization signals
        When fear index exceeds threshold, selective trading
        """
        signals = []
        for idx, row in self.data.iterrows():
            if pd.isna(row['value']):
                continue
            
            if row['value'] >= greed_threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.HOLD,
                    'strategy': 'GREED_OPTIMIZATION',
                    'sentiment_value': row['value'],
                    'reason': f'Extreme Greed detected (index: {row["value"]})',
                    'position_size_multiplier': 0.25,
                    'confidence': 'HIGH',
                    'note': 'Only trade highest conviction setups'
                })
        
        return signals
    
    def momentum_signal(self, threshold=5):
        """
        Generate momentum signals
        Based on daily sentiment changes
        """
        signals = []
        self.data['sentiment_change'] = self.data['value'].diff()
        
        for idx, row in self.data.iterrows():
            if pd.isna(row['sentiment_change']):
                continue
            
            if row['sentiment_change'] > threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.REDUCE_EXPOSURE,
                    'strategy': 'MOMENTUM',
                    'sentiment_change': row['sentiment_change'],
                    'reason': f'Sentiment increased by {row["sentiment_change"]:.1f} points',
                    'expected_pnl_impact': '-11.5%',
                    'confidence': 'MEDIUM'
                })
            elif row['sentiment_change'] < -threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.INCREASE_EXPOSURE,
                    'strategy': 'MOMENTUM',
                    'sentiment_change': row['sentiment_change'],
                    'reason': f'Sentiment decreased by {abs(row["sentiment_change"]):.1f} points',
                    'expected_pnl_impact': '+11.5%',
                    'confidence': 'MEDIUM'
                })
        
        return signals
    
    def volatility_signal(self, window=10, high_vol_threshold=8):
        """
        Generate volatility-based signals
        Scale positions with sentiment volatility
        """
        signals = []
        self.data['sentiment_volatility'] = self.data['value'].rolling(window).std()
        
        for idx, row in self.data.iterrows():
            if pd.isna(row['sentiment_volatility']):
                continue
            
            if row['sentiment_volatility'] > high_vol_threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.INCREASE_EXPOSURE,
                    'strategy': 'VOLATILITY_SIZING',
                    'sentiment_volatility': row['sentiment_volatility'],
                    'reason': f'High sentiment volatility: {row["sentiment_volatility"]:.2f}',
                    'position_size_multiplier': 2.0,
                    'confidence': 'HIGH'
                })
        
        return signals
    
    def fear_recovery_signal(self, fear_level=30, recovery_threshold=5):
        """
        Generate fear recovery signals
        When fear recovers from low levels
        """
        signals = []
        self.data['sentiment_change'] = self.data['value'].diff()
        
        for idx, row in self.data.iterrows():
            if pd.isna(row['sentiment_change']) or pd.isna(row['value']):
                continue
            
            if row['value'] < fear_level and row['sentiment_change'] > recovery_threshold:
                signals.append({
                    'date': row['date'],
                    'signal_type': SignalType.BUY,
                    'strategy': 'FEAR_RECOVERY',
                    'sentiment_value': row['value'],
                    'sentiment_change': row['sentiment_change'],
                    'reason': f'Fear recovery: Index at {row["value"]}, changed +{row["sentiment_change"]:.1f}',
                    'position_size_multiplier': 1.5,
                    'expected_return': 'Very High (+$97K avg)',
                    'confidence': 'VERY_HIGH'
                })
        
        return signals
    
    def generate_all_signals(self):
        """Generate all signal types"""
        all_signals = []
        
        all_signals.extend(self.contrarian_volume_signal())
        all_signals.extend(self.greed_optimization_signal())
        all_signals.extend(self.momentum_signal())
        all_signals.extend(self.volatility_signal())
        all_signals.extend(self.fear_recovery_signal())
        
        self.signals = sorted(all_signals, key=lambda x: x['date'])
        return self.signals
    
    def get_signals_for_date(self, date):
        """Get all signals for a specific date"""
        date = pd.to_datetime(date)
        return [s for s in self.signals if s['date'] == date]
