"""
Financial Data Extractor
Handles extraction of financial data from various APIs and sources
"""

import os
import pandas as pd
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging
from sqlalchemy import create_engine
import psycopg2
from psycopg2.extras import execute_values

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialDataExtractor:
    def __init__(self, db_connection_string: str):
        self.db_connection_string = db_connection_string
        self.engine = create_engine(db_connection_string)
        
    def extract_stock_data_alpha_vantage(self, symbol: str, api_key: str) -> pd.DataFrame:
        """Extract stock data from Alpha Vantage API"""
        base_url = "https://www.alphavantage.co/query"
        params = {
            "function": "TIME_SERIES_DAILY",
            "symbol": symbol,
            "outputsize": "compact",
            "apikey": api_key
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if "Time Series (Daily)" not in data:
                logger.error(f"No data returned for symbol {symbol}")
                return pd.DataFrame()
            
            time_series = data["Time Series (Daily)"]
            records = []
            
            for date_str, values in time_series.items():
                records.append({
                    "symbol": symbol,
                    "date": datetime.strptime(date_str, "%Y-%m-%d").date(),
                    "open_price": float(values["1. open"]),
                    "high_price": float(values["2. high"]),
                    "low_price": float(values["3. low"]),
                    "close_price": float(values["4. close"]),
                    "volume": int(values["5. volume"])
                })
            
            df = pd.DataFrame(records)
            logger.info(f"Extracted {len(df)} records for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error extracting data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def extract_economic_indicators_fred(self, series_id: str, api_key: str) -> pd.DataFrame:
        """Extract economic indicators from FRED API"""
        base_url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if "observations" not in data:
                logger.error(f"No data returned for series {series_id}")
                return pd.DataFrame()
            
            records = []
            for obs in data["observations"]:
                if obs["value"] != ".":
                    records.append({
                        "indicator_name": series_id,
                        "date": datetime.strptime(obs["date"], "%Y-%m-%d").date(),
                        "value": float(obs["value"]),
                        "units": data.get("units", "unknown")
                    })
            
            df = pd.DataFrame(records)
            logger.info(f"Extracted {len(df)} records for {series_id}")
            return df
            
        except Exception as e:
            logger.error(f"Error extracting FRED data for {series_id}: {str(e)}")
            return pd.DataFrame()
    
    def generate_sample_sentiment_data(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Generate sample market sentiment data"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate realistic sentiment patterns
        np.random.seed(42)  # For reproducibility
        sentiment_scores = []
        news_counts = []
        social_mentions = []
        
        base_sentiment = 0.0
        for i, date in enumerate(date_range):
            # Add some trend and noise to sentiment
            trend = 0.001 * i
            noise = np.random.normal(0, 0.1)
            weekly_pattern = 0.05 * np.sin(2 * np.pi * i / 7)  # Weekly pattern
            
            sentiment = base_sentiment + trend + noise + weekly_pattern
            sentiment = max(-1, min(1, sentiment))  # Clamp between -1 and 1
            
            sentiment_scores.append(sentiment)
            news_counts.append(max(0, int(np.random.poisson(50 + sentiment * 20))))
            social_mentions.append(max(0, int(np.random.poisson(200 + sentiment * 100))))
        
        df = pd.DataFrame({
            "date": date_range.date,
            "sentiment_score": sentiment_scores,
            "news_count": news_counts,
            "social_media_mentions": social_mentions
        })
        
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

def main():
    # Load environment variables
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "demo")  # Use demo key for testing
    fred_api_key = os.getenv("FRED_API_KEY", "demo")
    db_connection_string = os.getenv(
        "DATABASE_URL", 
        "postgresql+psycopg2://airflow:airflow@localhost:5432/financial_data"
    )
    
    extractor = FinancialDataExtractor(db_connection_string)
    
    # Extract stock data for major tech stocks
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    
    for symbol in symbols:
        stock_df = extractor.extract_stock_data_alpha_vantage(symbol, api_key)
        if not stock_df.empty:
            extractor.save_to_database(stock_df, "stock_prices")
    
    # Extract economic indicators
    indicators = ["GDP", "UNEMPLOYMENT_RATE", "CPIAUCSL"]  # FRED series IDs
    
    for indicator in indicators:
        econ_df = extractor.extract_economic_indicators_fred(indicator, fred_api_key)
        if not econ_df.empty:
            extractor.save_to_database(econ_df, "economic_indicators")
    
    # Generate sample sentiment data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    sentiment_df = extractor.generate_sample_sentiment_data(start_date, end_date)
    extractor.save_to_database(sentiment_df, "market_sentiment")
    
    logger.info("Data extraction completed successfully")

if __name__ == "__main__":
    main()
