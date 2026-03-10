{{ config(
    materialized='table'
) }}

WITH market_features AS (
    SELECT *
    FROM {{ ref('int_market_features') }}
),

-- Calculate rolling averages and volatility
rolling_metrics AS (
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
        -- 7-day rolling averages
        AVG(avg_daily_return) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS return_7d_avg,
        AVG(avg_price_range_pct) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS volatility_7d_avg,
        AVG(total_volume) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS volume_7d_avg,
        AVG(normalized_sentiment) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS sentiment_7d_avg,
        -- 30-day rolling averages
        AVG(avg_daily_return) OVER (ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS return_30d_avg,
        AVG(avg_price_range_pct) OVER (ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS volatility_30d_avg,
        AVG(total_volume) OVER (ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS volume_30d_avg,
        AVG(normalized_sentiment) OVER (ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS sentiment_30d_avg,
        -- Volatility (standard deviation)
        STDDEV(avg_daily_return) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS return_7d_std,
        STDDEV(avg_daily_return) OVER (ORDER BY date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS return_30d_std
    FROM market_features
),

-- Calculate market regime
market_regime AS (
    SELECT *,
        CASE 
            WHEN return_30d_avg > 0.01 AND return_30d_std < 0.02 THEN 'BULL_MARKET'
            WHEN return_30d_avg < -0.01 AND return_30d_std > 0.03 THEN 'BEAR_MARKET'
            WHEN return_30d_std > 0.04 THEN 'HIGH_VOLATILITY'
            ELSE 'NEUTRAL'
        END AS market_regime
    FROM rolling_metrics
)

SELECT * FROM market_regime
ORDER BY date DESC
