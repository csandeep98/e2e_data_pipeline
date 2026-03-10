"""
Financial Data ELT Pipeline DAG
Extracts, transforms, and loads financial data using dbt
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
sys.path.append('/opt/airflow/scripts')

from data_extractor import FinancialDataExtractor
from sample_data_generator import SampleDataGenerator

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
    'financial_elt_pipeline',
    default_args=default_args,
    description='ELT pipeline for financial data',
    schedule_interval='@daily',
    catchup=False,
    max_active_runs=1,
)

# Task 1: Extract financial data
def extract_financial_data(**context):
    """Extract financial data from various sources"""
    db_connection_string = "postgresql+psycopg2://airflow:airflow@postgres:5432/financial_data"
    
    # Use sample data generator for demo purposes
    generator = SampleDataGenerator(db_connection_string)
    generator.generate_all_data()
    
    return "Data extraction completed"

extract_task = PythonOperator(
    task_id='extract_financial_data',
    python_callable=extract_financial_data,
    dag=dag,
)

# Task 2: Run dbt models (staging)
dbt_run_staging = BashOperator(
    task_id='dbt_run_staging',
    bash_command='cd /dbt && dbt run --models staging --profiles-dir .',
    dag=dag,
)

# Task 3: Run dbt models (marts)
dbt_run_marts = BashOperator(
    task_id='dbt_run_marts',
    bash_command='cd /dbt && dbt run --models marts --profiles-dir .',
    dag=dag,
)

# Task 4: Run dbt models (analytics)
dbt_run_analytics = BashOperator(
    task_id='dbt_run_analytics',
    bash_command='cd /dbt && dbt run --models analytics --profiles-dir .',
    dag=dag,
)

# Task 5: Run dbt tests
dbt_test = BashOperator(
    task_id='dbt_test',
    bash_command='cd /dbt && dbt test --profiles-dir .',
    dag=dag,
)

# Task 6: Update data quality metrics
def update_data_quality_metrics(**context):
    """Update data quality metrics in the database"""
    postgres_hook = PostgresHook(postgres_conn_id='postgres_default')
    
    sql_queries = [
        """
        INSERT INTO analytics.data_quality_log (table_name, record_count, null_count, last_updated)
        SELECT 
            'stg_stock_prices' as table_name,
            COUNT(*) as record_count,
            COUNT(*) - COUNT(symbol) as null_count,
            CURRENT_TIMESTAMP as last_updated
        FROM analytics.stg_stock_prices
        WHERE date >= CURRENT_DATE - INTERVAL '1 day'
        """,
        """
        INSERT INTO analytics.data_quality_log (table_name, record_count, null_count, last_updated)
        SELECT 
            'stg_economic_indicators' as table_name,
            COUNT(*) as record_count,
            COUNT(*) - COUNT(indicator_name) as null_count,
            CURRENT_TIMESTAMP as last_updated
        FROM analytics.stg_economic_indicators
        WHERE date >= CURRENT_DATE - INTERVAL '1 day'
        """,
    ]
    
    for sql in sql_queries:
        try:
            postgres_hook.run(sql)
        except Exception as e:
            print(f"Error executing SQL: {e}")
    
    return "Data quality metrics updated"

data_quality_task = PythonOperator(
    task_id='update_data_quality_metrics',
    python_callable=update_data_quality_metrics,
    dag=dag,
)

# Define task dependencies
extract_task >> dbt_run_staging >> dbt_run_marts >> dbt_run_analytics >> dbt_test >> data_quality_task
