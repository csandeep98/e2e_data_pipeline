{{ config(
    materialized='incremental',
    unique_key='symbol_date',
    incremental_strategy='delete+insert'
) }}

WITH source AS (
    SELECT *
    FROM {{ source('raw_data', 'stock_prices') }}
    WHERE 1=1
    {% if is_incremental() %}
      AND date >= (SELECT MAX(date) FROM {{ this }})
    {% endif %}
),

renamed AS (
    SELECT
        id,
        symbol,
        date,
        open_price,
        high_price,
        low_price,
        close_price,
        volume,
        created_at,
        -- Calculate daily return
        (close_price - LAG(close_price) OVER (PARTITION BY symbol ORDER BY date)) / LAG(close_price) OVER (PARTITION BY symbol ORDER BY date) AS daily_return,
        -- Calculate price range
        (high_price - low_price) / open_price AS price_range_pct,
        -- Volume change
        volume - LAG(volume) OVER (PARTITION BY symbol ORDER BY date) AS volume_change
    FROM source
)

SELECT * FROM renamed
