-- Order-level views. Every analysis query reads from these, so no query
-- joins order_items to order_payments directly (that join fans out and
-- inflates revenue by ~27%).

-- One point per zip prefix (raw geolocation has ~53 rows per prefix).
DROP VIEW IF EXISTS geo_zip;
CREATE VIEW geo_zip AS
SELECT geolocation_zip_code_prefix AS zip_prefix,
       AVG(geolocation_lat)        AS lat,
       AVG(geolocation_lng)        AS lng
FROM geolocation
GROUP BY geolocation_zip_code_prefix;

-- One row per order: item totals.
DROP VIEW IF EXISTS order_items_agg;
CREATE VIEW order_items_agg AS
SELECT order_id,
       COUNT(*)                  AS n_items,
       COUNT(DISTINCT seller_id) AS n_sellers,
       SUM(price)                AS items_value,
       SUM(freight_value)        AS freight_value
FROM order_items
GROUP BY order_id;

-- One row per order: payment totals and the payment type carrying the most value.
DROP VIEW IF EXISTS order_payments_agg;
CREATE VIEW order_payments_agg AS
WITH ranked AS (
    SELECT order_id, payment_type, payment_value, payment_installments,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY payment_value DESC) AS rn
    FROM order_payments
)
SELECT order_id,
       SUM(payment_value)                              AS payment_total,
       COUNT(*)                                        AS n_payments,
       MAX(CASE WHEN rn = 1 THEN payment_type END)     AS main_payment_type,
       MAX(payment_installments)                       AS max_installments
FROM ranked
GROUP BY order_id;

-- One row per order: average review score (a few orders have 2+ reviews).
DROP VIEW IF EXISTS order_reviews_agg;
CREATE VIEW order_reviews_agg AS
SELECT order_id, AVG(review_score) AS review_score
FROM order_reviews
GROUP BY order_id;

-- The main fact table: exactly one row per order.
DROP VIEW IF EXISTS orders_clean;
CREATE VIEW orders_clean AS
SELECT o.order_id,
       c.customer_unique_id,
       c.customer_state,
       c.customer_city,
       o.order_status,
       o.order_purchase_timestamp                         AS purchase_ts,
       substr(o.order_purchase_timestamp, 1, 7)           AS purchase_month,
       o.order_delivered_customer_date                    AS delivered_ts,
       o.order_estimated_delivery_date                    AS estimated_ts,
       julianday(o.order_delivered_customer_date)
         - julianday(o.order_purchase_timestamp)          AS delivery_days,
       julianday(o.order_estimated_delivery_date)
         - julianday(o.order_purchase_timestamp)          AS promised_days,
       CASE WHEN o.order_delivered_customer_date IS NULL THEN NULL
            WHEN date(o.order_delivered_customer_date)
                 > date(o.order_estimated_delivery_date) THEN 1
            ELSE 0 END                                    AS is_late,
       i.n_items, i.n_sellers, i.items_value, i.freight_value,
       p.payment_total, p.n_payments, p.main_payment_type, p.max_installments,
       r.review_score
FROM orders o
JOIN customers               c USING (customer_id)
LEFT JOIN order_items_agg    i USING (order_id)
LEFT JOIN order_payments_agg p USING (order_id)
LEFT JOIN order_reviews_agg  r USING (order_id);
