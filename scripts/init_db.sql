-- Create MLflow database
CREATE DATABASE mlflow;

-- Create main financial data schema
CREATE SCHEMA IF NOT EXISTS raw_data;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS analytics;

-- Create source tables for financial data
CREATE TABLE IF NOT EXISTS raw_data.stock_prices (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    date DATE NOT NULL,
    open_price DECIMAL(10, 2),
    high_price DECIMAL(10, 2),
    low_price DECIMAL(10, 2),
    close_price DECIMAL(10, 2),
    volume BIGINT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, date)
);

CREATE TABLE IF NOT EXISTS raw_data.economic_indicators (
    id SERIAL PRIMARY KEY,
    indicator_name VARCHAR(100) NOT NULL,
    date DATE NOT NULL,
    value DECIMAL(15, 4),
    units VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(indicator_name, date)
);

CREATE TABLE IF NOT EXISTS raw_data.market_sentiment (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    sentiment_score DECIMAL(5, 4),
    news_count INTEGER,
    social_media_mentions INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(date)
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_stock_prices_symbol_date ON raw_data.stock_prices(symbol, date);
CREATE INDEX IF NOT EXISTS idx_economic_indicators_name_date ON raw_data.economic_indicators(indicator_name, date);
CREATE INDEX IF NOT EXISTS idx_market_sentiment_date ON raw_data.market_sentiment(date);

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA raw_data TO airflow;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA staging TO airflow;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA analytics TO airflow;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA raw_data TO airflow;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA staging TO airflow;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA analytics TO airflow;
