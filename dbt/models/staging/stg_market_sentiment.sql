{{ config(
    materialized='incremental',
    unique_key='date',
    incremental_strategy='delete+insert'
) }}

WITH source AS (
    SELECT *
    FROM {{ source('raw_data', 'market_sentiment') }}
    WHERE 1=1
    {% if is_incremental() %}
      AND date >= (SELECT MAX(date) FROM {{ this }})
    {% endif %}
),

renamed AS (
    SELECT
        id,
        date,
        sentiment_score,
        news_count,
        social_media_mentions,
        created_at,
        -- Normalize sentiment score to -1 to 1 range
        CASE 
            WHEN sentiment_score > 0.5 THEN 1
            WHEN sentiment_score < -0.5 THEN -1
            ELSE sentiment_score * 2
        END AS normalized_sentiment,
        -- Calculate sentiment momentum
        sentiment_score - LAG(sentiment_score) OVER (ORDER BY date) AS sentiment_momentum
    FROM source
)

SELECT * FROM renamed
