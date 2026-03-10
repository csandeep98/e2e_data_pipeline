"""
Sample Data Generator
Generates realistic financial data for testing purposes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SampleDataGenerator:
    def __init__(self, db_connection_string: str):
        self.db_connection_string = db_connection_string
        self.engine = create_engine(db_connection_string)
        np.random.seed(42)  # For reproducible results
    
    def generate_stock_prices(self, symbols: list, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate realistic stock price data"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        all_data = []
        
        for symbol in symbols:
            # Initialize base price for each stock
            base_price = np.random.uniform(50, 500)
            volatility = np.random.uniform(0.01, 0.03)
            trend = np.random.uniform(-0.0005, 0.0005)
            
            prices = []
            volumes = []
            
            for i, date in enumerate(date_range):
                # Generate realistic price movement
                daily_return = np.random.normal(trend, volatility)
                
                if i == 0:
                    price = base_price
                else:
                    price = prices[-1] * (1 + daily_return)
                
                # Add some market effects
                if date.weekday() >= 5:  # Weekend effect
                    price *= np.random.uniform(0.998, 1.002)
                
                # Generate volume (correlated with price movement)
                base_volume = np.random.uniform(1000000, 50000000)
                volume_multiplier = 1 + abs(daily_return) * 5  # Higher volume on big moves
                volume = int(base_volume * volume_multiplier)
                
                prices.append(price)
                volumes.append(volume)
            
            # Generate OHLC data from close prices
            for i, date in enumerate(date_range):
                close_price = prices[i]
                volume = volumes[i]
                
                # Generate realistic OHLC
                high = close_price * np.random.uniform(1.0, 1.02)
                low = close_price * np.random.uniform(0.98, 1.0)
                
                if i > 0:
                    prev_close = prices[i-1]
                    open_price = prev_close * np.random.uniform(0.999, 1.001)
                else:
                    open_price = close_price * np.random.uniform(0.998, 1.002)
                
                # Ensure OHLC relationships are valid
                high = max(high, open_price, close_price)
                low = min(low, open_price, close_price)
                
                all_data.append({
                    "symbol": symbol,
                    "date": date.date(),
                    "open_price": round(open_price, 2),
                    "high_price": round(high, 2),
                    "low_price": round(low, 2),
                    "close_price": round(close_price, 2),
                    "volume": volume
                })
        
        df = pd.DataFrame(all_data)
        logger.info(f"Generated {len(df)} stock price records for {len(symbols)} symbols")
        return df
    
    def generate_economic_indicators(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate realistic economic indicator data"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='M')  # Monthly data
        
        indicators = {
            "GDP": {"base": 21000, "trend": 0.002, "volatility": 0.005, "units": "Billions USD"},
            "UNEMPLOYMENT_RATE": {"base": 4.5, "trend": -0.01, "volatility": 0.2, "units": "Percent"},
            "INFLATION_RATE": {"base": 2.5, "trend": 0.005, "volatility": 0.3, "units": "Percent"},
            "INTEREST_RATE": {"base": 3.0, "trend": 0.001, "volatility": 0.1, "units": "Percent"},
            "CONSUMER_CONFIDENCE": {"base": 100, "trend": 0.1, "volatility": 2, "units": "Index"}
        }
        
        all_data = []
        
        for indicator_name, params in indicators.items():
            base_value = params["base"]
            trend = params["trend"]
            volatility = params["volatility"]
            units = params["units"]
            
            for i, date in enumerate(date_range):
                # Generate realistic economic data with trends and cycles
                monthly_change = np.random.normal(trend, volatility)
                
                # Add business cycle effects
                cycle_effect = 0.1 * np.sin(2 * np.pi * i / 12)  # Annual cycle
                
                if i == 0:
                    value = base_value
                else:
                    prev_value = all_data[-1]["value"] if all_data and all_data[-1]["indicator_name"] == indicator_name else base_value
                    value = prev_value * (1 + monthly_change) + cycle_effect
                
                # Ensure values stay within reasonable bounds
                if "RATE" in indicator_name:
                    value = max(0, min(value, 20))  # Rates between 0-20%
                elif indicator_name == "CONSUMER_CONFIDENCE":
                    value = max(0, min(value, 200))  # Index 0-200
                
                all_data.append({
                    "indicator_name": indicator_name,
                    "date": date.date(),
                    "value": round(value, 4),
                    "units": units
                })
        
        df = pd.DataFrame(all_data)
        logger.info(f"Generated {len(df)} economic indicator records")
        return df
    
    def generate_market_sentiment(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate realistic market sentiment data"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        all_data = []
        
        for i, date in enumerate(date_range):
            # Generate sentiment with trends and patterns
            base_sentiment = 0.0
            
            # Add weekly pattern (markets tend to be more optimistic Monday-Wednesday)
            weekly_pattern = 0.1 * np.cos(2 * np.pi * date.weekday() / 7)
            
            # Add random walk component
            random_walk = np.random.normal(0, 0.05)
            
            # Combine factors
            sentiment_score = base_sentiment + weekly_pattern + random_walk
            sentiment_score = max(-1, min(1, sentiment_score))  # Clamp between -1 and 1
            
            # Generate news count (higher on weekdays)
            base_news = 100 if date.weekday() < 5 else 30
            news_count = max(0, int(np.random.poisson(base_news + sentiment_score * 20)))
            
            # Generate social media mentions
            base_social = 1000 if date.weekday() < 5 else 300
            social_mentions = max(0, int(np.random.poisson(base_social + sentiment_score * 200)))
            
            all_data.append({
                "date": date.date(),
                "sentiment_score": round(sentiment_score, 4),
                "news_count": news_count,
                "social_media_mentions": social_mentions
            })
        
        df = pd.DataFrame(all_data)
        logger.info(f"Generated {len(df)} sentiment records")
        return df
    
    def save_to_database(self, df: pd.DataFrame, table_name: str, schema: str = "raw_data"):
        """Save DataFrame to PostgreSQL database"""
        try:
            df.to_sql(
                table_name,
                self.engine,
                schema=schema,
                if_exists="append",
                index=False,
                method="multi"
            )
            logger.info(f"Saved {len(df)} records to {schema}.{table_name}")
            
        except Exception as e:
            logger.error(f"Error saving to database: {str(e)}")
            raise
    
    def generate_all_data(self):
        """Generate all sample data"""
        # Define date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)
        
        # Generate stock data
        symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "JPM", "VISA", "JNJ", "WMT", "NVDA"]
        stock_df = self.generate_stock_prices(symbols, start_date, end_date)
        self.save_to_database(stock_df, "stock_prices")
        
        # Generate economic indicators
        econ_df = self.generate_economic_indicators(start_date, end_date)
        self.save_to_database(econ_df, "economic_indicators")
        
        # Generate market sentiment
        sentiment_df = self.generate_market_sentiment(start_date, end_date)
        self.save_to_database(sentiment_df, "market_sentiment")
        
        logger.info("All sample data generated successfully")

def main():
    db_connection_string = "postgresql+psycopg2://airflow:airflow@localhost:5432/financial_data"
    generator = SampleDataGenerator(db_connection_string)
    generator.generate_all_data()

if __name__ == "__main__":
    main()
