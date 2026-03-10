"""
Statistical Drift Detection
Implements various drift detection methods for monitoring model performance
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import StandardScaler
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DriftDetector:
    def __init__(self, db_connection_string: str, drift_threshold: float = 0.05):
        self.db_connection_string = db_connection_string
        self.engine = create_engine(db_connection_string)
        self.drift_threshold = drift_threshold
        
    def load_reference_data(self, days_back: int = 30) -> pd.DataFrame:
        """Load reference data for drift comparison"""
        query = f"""
        SELECT 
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
        WHERE date >= CURRENT_DATE - INTERVAL '{days_back} days'
        AND date < CURRENT_DATE - INTERVAL '7 days'
        ORDER BY date
        """
        
        df = pd.read_sql(query, self.engine)
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Loaded {len(df)} reference records")
        return df
    
    def load_current_data(self, days_back: int = 7) -> pd.DataFrame:
        """Load current data for drift detection"""
        query = f"""
        SELECT 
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
        WHERE date >= CURRENT_DATE - INTERVAL '{days_back} days'
        ORDER BY date
        """
        
        df = pd.read_sql(query, self.engine)
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        logger.info(f"Loaded {len(df)} current records")
        return df
    
    def kolmogorov_smirnov_test(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
        """Perform Kolmogorov-Smirnov test for each feature"""
        results = {}
        
        for column in reference_data.columns:
            if column in current_data.columns:
                ref_values = reference_data[column].dropna()
                curr_values = current_data[column].dropna()
                
                if len(ref_values) > 0 and len(curr_values) > 0:
                    ks_statistic, p_value = stats.ks_2samp(ref_values, curr_values)
                    results[column] = {
                        'ks_statistic': ks_statistic,
                        'p_value': p_value,
                        'drift_detected': p_value < self.drift_threshold
                    }
                else:
                    results[column] = {
                        'ks_statistic': np.nan,
                        'p_value': np.nan,
                        'drift_detected': False
                    }
        
        return results
    
    def jensen_shannon_divergence(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
        """Calculate Jensen-Shannon divergence for each feature"""
        results = {}
        
        for column in reference_data.columns:
            if column in current_data.columns:
                ref_values = reference_data[column].dropna()
                curr_values = current_data[column].dropna()
                
                if len(ref_values) > 0 and len(curr_values) > 0:
                    # Create histograms
                    bins = min(50, max(10, len(ref_values) // 10))
                    
                    ref_hist, bin_edges = np.histogram(ref_values, bins=bins, density=True)
                    curr_hist, _ = np.histogram(curr_values, bins=bin_edges, density=True)
                    
                    # Normalize to create probability distributions
                    ref_dist = ref_hist / np.sum(ref_hist)
                    curr_dist = curr_hist / np.sum(curr_hist)
                    
                    # Calculate Jensen-Shannon divergence
                    js_div = jensenshannon(ref_dist, curr_dist)
                    
                    results[column] = {
                        'js_divergence': js_div,
                        'drift_detected': js_div > self.drift_threshold
                    }
                else:
                    results[column] = {
                        'js_divergence': np.nan,
                        'drift_detected': False
                    }
        
        return results
    
    def population_stability_index(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
        """Calculate Population Stability Index (PSI) for each feature"""
        results = {}
        
        for column in reference_data.columns:
            if column in current_data.columns:
                ref_values = reference_data[column].dropna()
                curr_values = current_data[column].dropna()
                
                if len(ref_values) > 0 and len(curr_values) > 0:
                    # Create bins based on reference data
                    bins = min(10, max(5, len(ref_values) // 20))
                    bin_edges = np.percentile(ref_values, np.linspace(0, 100, bins + 1))
                    bin_edges = np.unique(bin_edges)
                    
                    # Calculate distributions
                    ref_counts, _ = np.histogram(ref_values, bins=bin_edges)
                    curr_counts, _ = np.histogram(curr_values, bins=bin_edges)
                    
                    # Convert to percentages
                    ref_pct = ref_counts / len(ref_values)
                    curr_pct = curr_counts / len(curr_values)
                    
                    # Calculate PSI
                    psi = 0
                    for i in range(len(ref_pct)):
                        if ref_pct[i] > 0 and curr_pct[i] > 0:
                            psi += (curr_pct[i] - ref_pct[i]) * np.log(curr_pct[i] / ref_pct[i])
                    
                    # PSI interpretation
                    if psi < 0.1:
                        drift_level = "No drift"
                    elif psi < 0.25:
                        drift_level = "Moderate drift"
                    else:
                        drift_level = "Significant drift"
                    
                    results[column] = {
                        'psi': psi,
                        'drift_level': drift_level,
                        'drift_detected': psi > 0.25
                    }
                else:
                    results[column] = {
                        'psi': np.nan,
                        'drift_level': "Insufficient data",
                        'drift_detected': False
                    }
        
        return results
    
    def statistical_summary_drift(self, reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
        """Compare statistical summaries between reference and current data"""
        results = {}
        
        for column in reference_data.columns:
            if column in current_data.columns:
                ref_values = reference_data[column].dropna()
                curr_values = current_data[column].dropna()
                
                if len(ref_values) > 0 and len(curr_values) > 0:
                    ref_stats = {
                        'mean': ref_values.mean(),
                        'std': ref_values.std(),
                        'median': ref_values.median(),
                        'q25': ref_values.quantile(0.25),
                        'q75': ref_values.quantile(0.75)
                    }
                    
                    curr_stats = {
                        'mean': curr_values.mean(),
                        'std': curr_values.std(),
                        'median': curr_values.median(),
                        'q25': curr_values.quantile(0.25),
                        'q75': curr_values.quantile(0.75)
                    }
                    
                    # Calculate percentage changes
                    mean_change = abs(curr_stats['mean'] - ref_stats['mean']) / ref_stats['mean'] if ref_stats['mean'] != 0 else 0
                    std_change = abs(curr_stats['std'] - ref_stats['std']) / ref_stats['std'] if ref_stats['std'] != 0 else 0
                    
                    results[column] = {
                        'reference_stats': ref_stats,
                        'current_stats': curr_stats,
                        'mean_change_pct': mean_change,
                        'std_change_pct': std_change,
                        'drift_detected': mean_change > 0.1 or std_change > 0.2
                    }
                else:
                    results[column] = {
                        'reference_stats': {},
                        'current_stats': {},
                        'mean_change_pct': np.nan,
                        'std_change_pct': np.nan,
                        'drift_detected': False
                    }
        
        return results
    
    def detect_drift(self) -> bool:
        """Main drift detection method"""
        try:
            # Load data
            reference_data = self.load_reference_data(days_back=30)
            current_data = self.load_current_data(days_back=7)
            
            if len(reference_data) == 0 or len(current_data) == 0:
                logger.warning("Insufficient data for drift detection")
                return False
            
            # Perform drift detection tests
            ks_results = self.kolmogorov_smirnov_test(reference_data, current_data)
            js_results = self.jensen_shannon_divergence(reference_data, current_data)
            psi_results = self.population_stability_index(reference_data, current_data)
            summary_results = self.statistical_summary_drift(reference_data, current_data)
            
            # Aggregate results
            drift_summary = {
                'timestamp': datetime.now(),
                'reference_period': f"{(datetime.now() - timedelta(days=30)).date()} to {(datetime.now() - timedelta(days=7)).date()}",
                'current_period': f"{(datetime.now() - timedelta(days=7)).date()} to {datetime.now().date()}",
                'ks_test': ks_results,
                'js_divergence': js_results,
                'psi': psi_results,
                'statistical_summary': summary_results
            }
            
            # Determine overall drift
            features_with_drift = 0
            total_features = 0
            
            for feature in reference_data.columns:
                total_features += 1
                drift_votes = 0
                
                if ks_results.get(feature, {}).get('drift_detected', False):
                    drift_votes += 1
                if js_results.get(feature, {}).get('drift_detected', False):
                    drift_votes += 1
                if psi_results.get(feature, {}).get('drift_detected', False):
                    drift_votes += 1
                if summary_results.get(feature, {}).get('drift_detected', False):
                    drift_votes += 1
                
                if drift_votes >= 2:  # Majority vote
                    features_with_drift += 1
            
            drift_percentage = features_with_drift / total_features if total_features > 0 else 0
            overall_drift_detected = drift_percentage > 0.3  # 30% of features showing drift
            
            drift_summary['overall_drift'] = {
                'features_with_drift': features_with_drift,
                'total_features': total_features,
                'drift_percentage': drift_percentage,
                'drift_detected': overall_drift_detected
            }
            
            # Log results to database
            self.log_drift_results(drift_summary)
            
            logger.info(f"Drift detection completed. Overall drift detected: {overall_drift_detected}")
            logger.info(f"Features with drift: {features_with_drift}/{total_features} ({drift_percentage:.1%})")
            
            return overall_drift_detected
            
        except Exception as e:
            logger.error(f"Error in drift detection: {str(e)}")
            return False
    
    def log_drift_results(self, drift_results: dict):
        """Log drift detection results to database"""
        try:
            # Create summary record
            overall_drift = drift_results['overall_drift']
            
            summary_data = {
                'detection_date': drift_results['timestamp'],
                'reference_period': drift_results['reference_period'],
                'current_period': drift_results['current_period'],
                'features_with_drift': overall_drift['features_with_drift'],
                'total_features': overall_drift['total_features'],
                'drift_percentage': overall_drift['drift_percentage'],
                'drift_detected': overall_drift['drift_detected'],
                'detailed_results': json.dumps(drift_results)
            }
            
            df = pd.DataFrame([summary_data])
            df.to_sql('drift_detection_log', self.engine, schema='analytics', if_exists='append', index=False)
            
            logger.info("Drift detection results logged to database")
            
        except Exception as e:
            logger.error(f"Error logging drift results: {str(e)}")

def main():
    db_connection_string = "postgresql+psycopg2://airflow:airflow@localhost:5432/financial_data"
    detector = DriftDetector(db_connection_string)
    drift_detected = detector.detect_drift()
    
    if drift_detected:
        print("⚠️  Data drift detected! Consider retraining models.")
    else:
        print("✅ No significant data drift detected.")

if __name__ == "__main__":
    main()
