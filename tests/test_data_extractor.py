"""
Tests for data extraction functionality
"""

import pytest
import pandas as pd
from unittest.mock import Mock, patch
import sys
import os

# Add the scripts directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from data_extractor import FinancialDataExtractor

class TestFinancialDataExtractor:
    @pytest.fixture
    def extractor(self):
        """Create a test extractor instance"""
        db_connection_string = "postgresql+psycopg2://test:test@localhost:5432/test"
        return FinancialDataExtractor(db_connection_string)
    
    @pytest.fixture
    def sample_stock_data(self):
        """Sample stock price data"""
        return pd.DataFrame({
            'symbol': ['AAPL', 'AAPL', 'AAPL'],
            'date': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'open_price': [150.0, 152.0, 151.0],
            'high_price': [155.0, 153.0, 154.0],
            'low_price': [149.0, 150.0, 149.5],
            'close_price': [152.0, 151.0, 153.0],
            'volume': [1000000, 1200000, 1100000]
        })
    
    def test_extract_stock_data_success(self, extractor, sample_stock_data):
        """Test successful stock data extraction"""
        with patch('requests.get') as mock_get:
            mock_response = Mock()
            mock_response.raise_for_status.return_value = None
            mock_response.json.return_value = {
                "Time Series (Daily)": {
                    "2024-01-01": {
                        "1. open": "150.0",
                        "2. high": "155.0",
                        "3. low": "149.0",
                        "4. close": "152.0",
                        "5. volume": "1000000"
                    },
                    "2024-01-02": {
                        "1. open": "152.0",
                        "2. high": "153.0",
                        "3. low": "150.0",
                        "4. close": "151.0",
                        "5. volume": "1200000"
                    }
                }
            }
            mock_get.return_value = mock_response
            
            result = extractor.extract_stock_data_alpha_vantage("AAPL", "demo_key")
            
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 2
            assert list(result.columns) == ['symbol', 'date', 'open_price', 'high_price', 'low_price', 'close_price', 'volume']
            assert result['symbol'].iloc[0] == 'AAPL'
    
    def test_extract_stock_data_api_error(self, extractor):
        """Test handling of API errors"""
        with patch('requests.get') as mock_get:
            mock_get.side_effect = Exception("API Error")
            
            result = extractor.extract_stock_data_alpha_vantage("AAPL", "demo_key")
            
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 0
    
    def test_generate_sample_sentiment_data(self, extractor):
        """Test sentiment data generation"""
        from datetime import datetime, timedelta
        
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 1, 10)
        
        result = extractor.generate_sample_sentiment_data(start_date, end_date)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 10
        assert list(result.columns) == ['date', 'sentiment_score', 'news_count', 'social_media_mentions']
        assert all(result['sentiment_score'].between(-1, 1))
        assert all(result['news_count'] >= 0)
        assert all(result['social_media_mentions'] >= 0)

if __name__ == "__main__":
    pytest.main([__file__])
