import numpy as np

class PositionSizer:
    """Calculate position sizes based on sentiment and account parameters"""
    
    def __init__(self, base_position_size=1.0, max_position_size=2.0):
        """
        Initialize position sizer
        
        Parameters:
        base_position_size: Base size for normal conditions
        max_position_size: Maximum allowed position size
        """
        self.base_size = base_position_size
        self.max_size = max_position_size
    
    def contrarian_volume_sizing(self, fear_greed_value):
        """
        Strategy 1: Position size for Contrarian Volume Play
        Increase size during fear, decrease during greed
        """
        if fear_greed_value <= 25:
            return min(self.base_size * 2.0, self.max_size)  # Extreme Fear: 200%
        elif fear_greed_value <= 50:
            return self.base_size * 1.5  # Fear: 150%
        elif fear_greed_value <= 75:
            return self.base_size * 0.75  # Greed: 75%
        else:
            return self.base_size * 0.5  # Extreme Greed: 50%
    
    def greed_optimization_sizing(self, fear_greed_value):
        """
        Strategy 2: Position size for Greed Optimization
        Only trade during extreme greed, very small positions
        """
        if fear_greed_value >= 75:
            return self.base_size * 0.25  # Extreme Greed: 25%
        else:
            return 0  # No trading
    
    def volatility_adjusted_sizing(self, sentiment_volatility):
        """
        Strategy 4: Position size based on sentiment volatility
        Higher volatility = higher position size
        """
        if sentiment_volatility is None:
            return self.base_size
        
        if sentiment_volatility > 8:
            return min(self.base_size * 2.0, self.max_size)  # High vol: 200%
        elif sentiment_volatility > 4:
            return self.base_size  # Medium vol: 100%
        else:
            return self.base_size * 0.5  # Low vol: 50%
    
    def momentum_adjusted_sizing(self, sentiment_change, current_size):
        """
        Strategy 3: Adjust position size based on sentiment momentum
        """
        if sentiment_change > 5:
            # Sentiment increased (becoming greedy)
            return current_size * 0.85  # Reduce by 15%
        elif sentiment_change < -5:
            # Sentiment decreased (becoming fearful)
            return current_size * 1.15  # Increase by 15%
        else:
            return current_size
    
    def fear_recovery_sizing(self, fear_greed_value, sentiment_change):
        """
        Strategy 5: Position size for Fear Recovery
        """
        if fear_greed_value < 30 and sentiment_change > 5:
            return min(self.base_size * 1.75, self.max_size)  # 175%
        else:
            return self.base_size
    
    def combined_sizing(self, fear_greed_value, sentiment_volatility=None, sentiment_change=None):
        """
        Combine multiple sizing strategies
        """
        # Start with contrarian sizing
        size = self.contrarian_volume_sizing(fear_greed_value)
        
        # Apply volatility adjustment
        if sentiment_volatility is not None:
            vol_adjustment = self.volatility_adjusted_sizing(sentiment_volatility)
            # Average the two approaches
            size = (size + vol_adjustment) / 2
        
        # Apply momentum adjustment
        if sentiment_change is not None:
            size = self.momentum_adjusted_sizing(sentiment_change, size)
        
        # Cap at max size
        return min(size, self.max_size)
