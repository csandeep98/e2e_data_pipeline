{{ config(
    materialized='table'
) }}

WITH stock_prices AS (
    SELECT *
    FROM {{ ref('stg_stock_prices') }}
),

economic_indicators AS (
    SELECT *
    FROM {{ ref('stg_economic_indicators') }}
),

market_sentiment AS (
    SELECT *
    FROM {{ ref('stg_market_sentiment') }}
),

-- Pivot economic indicators for easier joining
economic_pivot AS (
    SELECT 
        date,
        MAX(CASE WHEN indicator_name = 'GDP' THEN value END) AS gdp_value,
        MAX(CASE WHEN indicator_name = 'UNEMPLOYMENT_RATE' THEN value END) AS unemployment_rate,
        MAX(CASE WHEN indicator_name = 'INFLATION_RATE' THEN value END) AS inflation_rate,
        MAX(CASE WHEN indicator_name = 'INTEREST_RATE' THEN value END) AS interest_rate,
        MAX(CASE WHEN indicator_name = 'CONSUMER_CONFIDENCE' THEN value END) AS consumer_confidence
    FROM economic_indicators
    GROUP BY date
),

-- Aggregate stock data by date
daily_market_summary AS (
    SELECT 
        date,
        AVG(close_price) AS avg_close_price,
        AVG(daily_return) AS avg_daily_return,
        AVG(price_range_pct) AS avg_price_range_pct,
        SUM(volume) AS total_volume,
        COUNT(DISTINCT symbol) AS num_stocks
    FROM stock_prices
    GROUP BY date
),

-- Combine all features
market_features AS (
    SELECT 
        COALESCE(m.date, e.date, s.date) AS date,
        m.avg_close_price,
        m.avg_daily_return,
        m.avg_price_range_pct,
        m.total_volume,
        m.num_stocks,
        e.gdp_value,
        e.unemployment_rate,
        e.inflation_rate,
        e.interest_rate,
        e.consumer_confidence,
        s.sentiment_score,
        s.normalized_sentiment,
        s.sentiment_momentum,
        s.news_count,
        s.social_media_mentions
    FROM daily_market_summary m
    FULL OUTER JOIN economic_pivot e ON m.date = e.date
    FULL OUTER JOIN market_sentiment s ON COALESCE(m.date, e.date) = s.date
)

SELECT * FROM market_features
ORDER BY date DESC
