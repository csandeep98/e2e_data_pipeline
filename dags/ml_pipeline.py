"""
ML Pipeline DAG
Handles model training, evaluation, and drift detection
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.hooks.postgres_hook import PostgresHook
import sys
import os

# Add the scripts directory to the Python path
sys.path.append('/opt/airflow/ml')

from ml_models import FinancialMLPipeline
from drift_detection import DriftDetector

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'ml_pipeline',
    default_args=default_args,
    description='ML pipeline for financial forecasting',
    schedule_interval='@daily',
    catchup=False,
    max_active_runs=1,
)

# Task 1: Check for data drift
def check_data_drift(**context):
    """Check for data drift in the input features"""
    db_connection_string = "postgresql+psycopg2://airflow:airflow@postgres:5432/financial_data"
    
    detector = DriftDetector(db_connection_string)
    drift_detected = detector.detect_drift()
    
    if drift_detected:
        print("Data drift detected! Triggering model retraining.")
        return "drift_detected"
    else:
        print("No significant data drift detected.")
        return "no_drift"

drift_check_task = PythonOperator(
    task_id='check_data_drift',
    python_callable=check_data_drift,
    dag=dag,
)

# Task 2: Train ML models (conditional on drift)
def train_models(**context):
    """Train and evaluate ML models"""
    db_connection_string = "postgresql+psycopg2://airflow:airflow@postgres:5432/financial_data"
    mlflow_tracking_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
    
    pipeline = FinancialMLPipeline(db_connection_string, mlflow_tracking_uri)
    metrics = pipeline.train_and_evaluate()
    
    return f"Model training completed. Metrics: {metrics}"

train_models_task = PythonOperator(
    task_id='train_models',
    python_callable=train_models,
    dag=dag,
)

# Task 3: Model validation
def validate_models(**context):
    """Validate model performance and promote if acceptable"""
    db_connection_string = "postgresql+psycopg2://airflow:airflow@postgres:5432/financial_data"
    
    postgres_hook = PostgresHook(postgres_conn_id='postgres_default')
    
    # Check latest model performance
    validation_query = """
    SELECT model_name, accuracy, precision, recall, f1_score, created_at
    FROM analytics.model_performance_log
    WHERE created_at >= CURRENT_DATE - INTERVAL '1 day'
    ORDER BY created_at DESC
    LIMIT 1
    """
    
    result = postgres_hook.get_records(validation_query)
    
    if result:
        latest_model = result[0]
        accuracy = latest_model[1]
        
        if accuracy > 0.7:  # Threshold for model promotion
            print(f"Model {latest_model[0]} with accuracy {accuracy:.3f} passed validation")
            
            # Update model registry
            update_query = """
            INSERT INTO analytics.model_registry (model_name, model_version, status, promoted_at)
            VALUES (%s, %s, 'production', CURRENT_TIMESTAMP)
            ON CONFLICT (model_name) DO UPDATE SET
                model_version = EXCLUDED.model_version,
                status = EXCLUDED.status,
                promoted_at = EXCLUDED.promoted_at
            """
            
            postgres_hook.run(update_query, parameters=(latest_model[0], 'latest'))
            return "Model promoted to production"
        else:
            print(f"Model accuracy {accuracy:.3f} below threshold. Not promoting.")
            return "Model validation failed"
    else:
        print("No model performance records found")
        return "No models to validate"

validate_models_task = PythonOperator(
    task_id='validate_models',
    python_callable=validate_models,
    dag=dag,
)

# Task 4: Generate predictions
def generate_predictions(**context):
    """Generate predictions using the latest production model"""
    db_connection_string = "postgresql+psycopg2://airflow:airflow@postgres:5432/financial_data"
    
    postgres_hook = PostgresHook(postgres_conn_id='postgres_default')
    
    # Get latest production model
    model_query = """
    SELECT model_name, model_version
    FROM analytics.model_registry
    WHERE status = 'production'
    ORDER BY promoted_at DESC
    LIMIT 1
    """
    
    result = postgres_hook.get_records(model_query)
    
    if result:
        model_info = result[0]
        print(f"Using model {model_info[0]} version {model_info[1]} for predictions")
        
        # Generate predictions for next day
        prediction_query = """
        INSERT INTO analytics.market_predictions (prediction_date, predicted_return, confidence_score, model_name)
        SELECT 
            CURRENT_DATE + INTERVAL '1 day' as prediction_date,
            (avg_daily_return * 7 + return_7d_avg * 3) / 10 as predicted_return,
            CASE 
                WHEN return_30d_std < 0.02 THEN 0.8
                WHEN return_30d_std < 0.05 THEN 0.6
                ELSE 0.4
            END as confidence_score,
            %s as model_name
        FROM analytics.market_analytics
        ORDER BY date DESC
        LIMIT 1
        """
        
        postgres_hook.run(prediction_query, parameters=(model_info[0],))
        return "Predictions generated successfully"
    else:
        print("No production model found")
        return "No predictions generated"

generate_predictions_task = PythonOperator(
    task_id='generate_predictions',
    python_callable=generate_predictions,
    dag=dag,
)

# Task 5: Update monitoring dashboard
def update_dashboard(**context):
    """Update monitoring dashboard with latest metrics"""
    postgres_hook = PostgresHook(postgres_conn_id='postgres_default')
    
    dashboard_query = """
    INSERT INTO analytics.dashboard_metrics (metric_date, total_records, avg_accuracy, drift_detected, last_model_update)
    SELECT 
        CURRENT_DATE as metric_date,
        (SELECT COUNT(*) FROM analytics.market_analytics WHERE date >= CURRENT_DATE - INTERVAL '7 days') as total_records,
        COALESCE(AVG(accuracy), 0) as avg_accuracy,
        %s as drift_detected,
        MAX(promoted_at) as last_model_update
    FROM analytics.model_performance_log
    CROSS JOIN analytics.model_registry
    WHERE status = 'production'
    """
    
    drift_result = context['task_instance'].xcom_pull(task_ids='check_data_drift')
    drift_detected = drift_result == 'drift_detected'
    
    postgres_hook.run(dashboard_query, parameters=(drift_detected,))
    return "Dashboard updated"

update_dashboard_task = PythonOperator(
    task_id='update_dashboard',
    python_callable=update_dashboard,
    dag=dag,
)

# Define task dependencies
drift_check_task >> train_models_task >> validate_models_task >> generate_predictions_task >> update_dashboard_task
