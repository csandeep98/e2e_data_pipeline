"""
Financial ML Pipeline
Handles model training, evaluation, and MLflow tracking
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialMLPipeline:
    def __init__(self, db_connection_string: str, mlflow_tracking_uri: str):
        self.db_connection_string = db_connection_string
        self.engine = create_engine(db_connection_string)
        self.mlflow_tracking_uri = mlflow_tracking_uri
        
        # Set up MLflow
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment("financial_forecasting")
        
        # Initialize models
        self.models = {
            'linear_regression': LinearRegression(),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        self.scaler = StandardScaler()
    
    def load_feature_data(self) -> pd.DataFrame:
        """Load feature data from the database"""
        query = """
        SELECT 
            date,
            avg_close_price,
            avg_daily_return,
            avg_price_range_pct,
            total_volume,
            num_stocks,
            gdp_value,
            unemployment_rate,
            inflation_rate,
            interest_rate,
            consumer_confidence,
            sentiment_score,
            normalized_sentiment,
            sentiment_momentum,
            news_count,
            social_media_mentions,
            return_7d_avg,
            return_30d_avg,
            volatility_7d_avg,
            volatility_30d_avg,
            return_7d_std,
            return_30d_std
        FROM analytics.market_analytics
        WHERE date >= CURRENT_DATE - INTERVAL '2 years'
        ORDER BY date
        """
        
        df = pd.read_sql(query, self.engine)
        
        # Handle missing values
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} features")
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """Prepare features for ML training"""
        # Define feature columns
        feature_columns = [
            'avg_close_price', 'avg_price_range_pct', 'total_volume', 'num_stocks',
            'gdp_value', 'unemployment_rate', 'inflation_rate', 'interest_rate',
            'consumer_confidence', 'sentiment_score', 'normalized_sentiment',
            'sentiment_momentum', 'news_count', 'social_media_mentions',
            'return_7d_avg', 'return_30d_avg', 'volatility_7d_avg', 'volatility_30d_avg',
            'return_7d_std', 'return_30d_std'
        ]
        
        # Target variable: next day's return
        df['target_return'] = df['avg_daily_return'].shift(-1)
        
        # Remove last row (no target)
        df = df[:-1]
        
        # Prepare features and target
        X = df[feature_columns].values
        y = df['target_return'].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y, feature_columns
    
    def train_and_evaluate_models(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Train and evaluate multiple models"""
        # Use time series split for more realistic evaluation
        tscv = TimeSeriesSplit(n_splits=5)
        
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            
            fold_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_val)
                
                # Calculate metrics
                mse = mean_squared_error(y_val, y_pred)
                mae = mean_absolute_error(y_val, y_pred)
                r2 = r2_score(y_val, y_pred)
                
                fold_scores.append({
                    'fold': fold,
                    'mse': mse,
                    'mae': mae,
                    'r2': r2,
                    'rmse': np.sqrt(mse)
                })
            
            # Calculate average metrics
            avg_metrics = {
                'mse': np.mean([s['mse'] for s in fold_scores]),
                'mae': np.mean([s['mae'] for s in fold_scores]),
                'r2': np.mean([s['r2'] for s in fold_scores]),
                'rmse': np.mean([s['rmse'] for s in fold_scores])
            }
            
            results[model_name] = {
                'model': model,
                'metrics': avg_metrics,
                'fold_scores': fold_scores
            }
            
            logger.info(f"{model_name} - R2: {avg_metrics['r2']:.4f}, RMSE: {avg_metrics['rmse']:.4f}")
        
        return results
    
    def log_to_mlflow(self, model_name: str, model, metrics: dict, X_train: np.ndarray, y_train: np.ndarray):
        """Log model and metrics to MLflow"""
        with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log parameters
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("training_samples", len(X_train))
            
            # Log metrics
            mlflow.log_metric("mse", metrics['mse'])
            mlflow.log_metric("mae", metrics['mae'])
            mlflow.log_metric("r2", metrics['r2'])
            mlflow.log_metric("rmse", metrics['rmse'])
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Log scaler
            mlflow.sklearn.log_model(self.scaler, "scaler")
            
            logger.info(f"Logged {model_name} to MLflow")
    
    def save_best_model(self, model_name: str, model, metrics: dict):
        """Save the best model to file system"""
        model_dir = "/mlflow/models"
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(model_dir, f"{model_name}_latest.pkl")
        joblib.dump(model, model_path)
        
        # Save scaler
        scaler_path = os.path.join(model_dir, "scaler_latest.pkl")
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Saved {model_name} to {model_path}")
    
    def log_performance_to_database(self, model_name: str, metrics: dict):
        """Log model performance to database"""
        performance_data = {
            'model_name': model_name,
            'accuracy': metrics['r2'],
            'precision': 0.0,  # Not applicable for regression
            'recall': 0.0,     # Not applicable for regression
            'f1_score': 0.0,   # Not applicable for regression
            'mse': metrics['mse'],
            'mae': metrics['mae'],
            'rmse': metrics['rmse'],
            'created_at': datetime.now()
        }
        
        df = pd.DataFrame([performance_data])
        df.to_sql('model_performance_log', self.engine, schema='analytics', if_exists='append', index=False)
        
        logger.info(f"Logged {model_name} performance to database")
    
    def train_and_evaluate(self) -> dict:
        """Main training and evaluation pipeline"""
        try:
            # Load data
            df = self.load_feature_data()
            
            # Prepare features
            X, y, feature_names = self.prepare_features(df)
            
            # Split data for final training
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train and evaluate models
            results = self.train_and_evaluate_models(X_train, y_train)
            
            # Find best model
            best_model_name = max(results.keys(), key=lambda k: results[k]['metrics']['r2'])
            best_model = results[best_model_name]['model']
            best_metrics = results[best_model_name]['metrics']
            
            logger.info(f"Best model: {best_model_name} with R2: {best_metrics['r2']:.4f}")
            
            # Log all models to MLflow
            for model_name, result in results.items():
                self.log_to_mlflow(model_name, result['model'], result['metrics'], X_train, y_train)
                self.log_performance_to_database(model_name, result['metrics'])
            
            # Save best model
            self.save_best_model(best_model_name, best_model, best_metrics)
            
            return {
                'best_model': best_model_name,
                'metrics': best_metrics,
                'all_results': {k: v['metrics'] for k, v in results.items()}
            }
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {str(e)}")
            raise
    
    def predict_next_day(self, model_name: str = None) -> dict:
        """Make predictions for the next day"""
        try:
            # Load latest data
            df = self.load_feature_data()
            
            # Prepare features
            X, y, feature_names = self.prepare_features(df)
            
            # Use latest data point for prediction
            latest_features = X[-1:].reshape(1, -1)
            
            # Load model
            if model_name is None:
                # Use best model from previous training
                model_path = "/mlflow/models/random_forest_latest.pkl"
            else:
                model_path = f"/mlflow/models/{model_name}_latest.pkl"
            
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                scaler = joblib.load("/mlflow/models/scaler_latest.pkl")
                
                # Make prediction
                prediction = model.predict(latest_features)[0]
                
                # Calculate confidence interval (simplified)
                recent_returns = df['avg_daily_return'].tail(30)
                std_dev = recent_returns.std()
                confidence_interval = (prediction - 1.96*std_dev, prediction + 1.96*std_dev)
                
                return {
                    'predicted_return': prediction,
                    'confidence_interval': confidence_interval,
                    'prediction_date': datetime.now().date() + timedelta(days=1),
                    'model_used': model_name or 'random_forest'
                }
            else:
                logger.error(f"Model file not found: {model_path}")
                return {}
                
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return {}

def main():
    db_connection_string = "postgresql+psycopg2://airflow:airflow@localhost:5432/financial_data"
    mlflow_tracking_uri = "http://localhost:5000"
    
    pipeline = FinancialMLPipeline(db_connection_string, mlflow_tracking_uri)
    results = pipeline.train_and_evaluate()
    
    # Make prediction
    prediction = pipeline.predict_next_day()
    logger.info(f"Next day prediction: {prediction}")

if __name__ == "__main__":
    main()
