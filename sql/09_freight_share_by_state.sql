-- Q9. Freight as a share of order value, by customer state.
SELECT customer_state,
       COUNT(*)                                                    AS orders,
       ROUND(AVG(freight_value), 2)                                AS avg_freight,
       ROUND(100.0 * SUM(freight_value) / SUM(items_value + freight_value), 1) AS freight_share_pct
FROM orders_clean
WHERE order_status NOT IN ('canceled', 'unavailable') AND items_value IS NOT NULL
GROUP BY customer_state
ORDER BY freight_share_pct DESC;
