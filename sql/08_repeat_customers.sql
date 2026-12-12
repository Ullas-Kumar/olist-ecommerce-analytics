-- Q8. How many orders each customer places (customer_unique_id, not customer_id:
-- Olist issues a new customer_id for every order).
WITH per_customer AS (
    SELECT customer_unique_id, COUNT(*) AS n_orders
    FROM orders_clean
    WHERE order_status NOT IN ('canceled', 'unavailable')
    GROUP BY customer_unique_id
)
SELECT CASE WHEN n_orders >= 3 THEN '3+' ELSE CAST(n_orders AS TEXT) END AS orders_per_customer,
       COUNT(*)                                                         AS customers,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)               AS pct_customers
FROM per_customer
GROUP BY orders_per_customer
ORDER BY orders_per_customer;
