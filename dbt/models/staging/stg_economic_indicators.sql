{{ config(
    materialized='incremental',
    unique_key='indicator_date',
    incremental_strategy='delete+insert'
) }}

WITH source AS (
    SELECT *
    FROM {{ source('raw_data', 'economic_indicators') }}
    WHERE 1=1
    {% if is_incremental() %}
      AND date >= (SELECT MAX(date) FROM {{ this }})
    {% endif %}
),

renamed AS (
    SELECT
        id,
        indicator_name,
        date,
        value,
        units,
        created_at,
        -- Calculate month-over-month change
        (value - LAG(value) OVER (PARTITION BY indicator_name ORDER BY date)) / LAG(value) OVER (PARTITION BY indicator_name ORDER BY date) AS mom_change,
        -- Calculate year-over-year change
        (value - LAG(value, 12) OVER (PARTITION BY indicator_name ORDER BY date)) / LAG(value, 12) OVER (PARTITION BY indicator_name ORDER BY date) AS yoy_change
    FROM source
)

SELECT * FROM renamed
