"""
Tests for ML models functionality
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the ml directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml'))

from ml_models import FinancialMLPipeline

class TestFinancialMLPipeline:
    @pytest.fixture
    def pipeline(self):
        """Create a test pipeline instance"""
        db_connection_string = "postgresql+psycopg2://test:test@localhost:5432/test"
        mlflow_tracking_uri = "http://localhost:5000"
        return FinancialMLPipeline(db_connection_string, mlflow_tracking_uri)
    
    @pytest.fixture
    def sample_feature_data(self):
        """Sample feature data for testing"""
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        data = {
            'date': dates,
            'avg_close_price': np.random.uniform(100, 200, 100),
            'avg_daily_return': np.random.normal(0, 0.02, 100),
            'avg_price_range_pct': np.random.uniform(0.01, 0.05, 100),
            'total_volume': np.random.uniform(1000000, 50000000, 100),
            'num_stocks': np.random.randint(5, 15, 100),
            'gdp_value': np.random.uniform(20000, 22000, 100),
            'unemployment_rate': np.random.uniform(3, 7, 100),
            'inflation_rate': np.random.uniform(1, 5, 100),
            'interest_rate': np.random.uniform(1, 5, 100),
            'consumer_confidence': np.random.uniform(80, 120, 100),
            'sentiment_score': np.random.uniform(-1, 1, 100),
            'normalized_sentiment': np.random.uniform(-1, 1, 100),
            'sentiment_momentum': np.random.uniform(-0.1, 0.1, 100),
            'news_count': np.random.randint(20, 100, 100),
            'social_media_mentions': np.random.randint(100, 1000, 100),
            'return_7d_avg': np.random.normal(0, 0.02, 100),
            'return_30d_avg': np.random.normal(0, 0.02, 100),
            'volatility_7d_avg': np.random.uniform(0.01, 0.05, 100),
            'volatility_30d_avg': np.random.uniform(0.01, 0.05, 100),
            'return_7d_std': np.random.uniform(0.01, 0.04, 100),
            'return_30d_std': np.random.uniform(0.01, 0.04, 100)
        }
        
        return pd.DataFrame(data)
    
    def test_prepare_features(self, pipeline, sample_feature_data):
        """Test feature preparation"""
        X, y, feature_names = pipeline.prepare_features(sample_feature_data)
        
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert isinstance(feature_names, list)
        
        # Check dimensions
        assert X.shape[1] == len(feature_names)
        assert len(y) == len(X)
        assert len(feature_names) == 21  # Expected number of features
        
        # Check no NaN values
        assert not np.isnan(X).any()
        assert not np.isnan(y).any()
    
    def test_train_and_evaluate_models(self, pipeline, sample_feature_data):
        """Test model training and evaluation"""
        X, y, _ = pipeline.prepare_features(sample_feature_data)
        
        # Use smaller data for faster testing
        X_train = X[:50]
        y_train = y[:50]
        
        results = pipeline.train_and_evaluate_models(X_train, y_train)
        
        assert isinstance(results, dict)
        assert len(results) == 3  # Three models
        
        for model_name, result in results.items():
            assert 'model' in result
            assert 'metrics' in result
            assert 'fold_scores' in result
            
            metrics = result['metrics']
            assert 'mse' in metrics
            assert 'mae' in metrics
            assert 'r2' in metrics
            assert 'rmse' in metrics
            
            # Check metric values are reasonable
            assert metrics['mse'] >= 0
            assert metrics['mae'] >= 0
            assert metrics['rmse'] >= 0
            assert -1 <= metrics['r2'] <= 1
    
    @patch('ml.models.ml.create_engine')
    def test_load_feature_data(self, mock_create_engine, pipeline):
        """Test loading feature data from database"""
        # Mock database response
        mock_engine = Mock()
        mock_create_engine.return_value = mock_engine
        
        sample_data = pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=10),
            'avg_close_price': [100] * 10,
            'avg_daily_return': [0.01] * 10
        })
        
        mock_engine.execute.return_value.fetchall.return_value = sample_data.values
        mock_engine.execute.return_value.keys.return_value = sample_data.columns.tolist()
        
        with patch('pandas.read_sql', return_value=sample_data):
            result = pipeline.load_feature_data()
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
    
    def test_predict_next_day_no_model(self, pipeline):
        """Test prediction when no model file exists"""
        with patch('os.path.exists', return_value=False):
            result = pipeline.predict_next_day()
            
            assert result == {}
    
    def test_predict_next_day_with_model(self, pipeline):
        """Test prediction with existing model"""
        mock_model = Mock()
        mock_model.predict.return_value = [0.02]
        
        mock_scaler = Mock()
        mock_scaler.transform.return_value = np.array([[1, 2, 3]])
        
        with patch('os.path.exists', return_value=True), \
             patch('joblib.load', side_effect=[mock_model, mock_scaler]), \
             patch.object(pipeline, 'load_feature_data', return_value=pd.DataFrame({
                 'avg_close_price': [100],
                 'avg_daily_return': [0.01],
                 'avg_price_range_pct': [0.02],
                 'total_volume': [1000000],
                 'num_stocks': [10],
                 'gdp_value': [21000],
                 'unemployment_rate': [4.5],
                 'inflation_rate': [2.5],
                 'interest_rate': [3.0],
                 'consumer_confidence': [100],
                 'sentiment_score': [0.1],
                 'normalized_sentiment': [0.1],
                 'sentiment_momentum': [0.01],
                 'news_count': [50],
                 'social_media_mentions': [200],
                 'return_7d_avg': [0.01],
                 'return_30d_avg': [0.01],
                 'volatility_7d_avg': [0.02],
                 'volatility_30d_avg': [0.02],
                 'return_7d_std': [0.015],
                 'return_30d_std': [0.015]
             })):
            
            result = pipeline.predict_next_day()
            
            assert 'predicted_return' in result
            assert 'confidence_interval' in result
            assert 'prediction_date' in result
            assert 'model_used' in result
            
            assert isinstance(result['predicted_return'], float)
            assert len(result['confidence_interval']) == 2

if __name__ == "__main__":
    pytest.main([__file__])
