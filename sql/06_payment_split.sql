-- Q6. Payment type split (by the type carrying most of each order's value).
SELECT main_payment_type,
       COUNT(*)                                              AS orders,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)    AS pct_orders,
       ROUND(AVG(payment_total), 2)                          AS avg_order_value,
       ROUND(AVG(max_installments), 1)                       AS avg_installments
FROM orders_clean
WHERE main_payment_type IS NOT NULL
GROUP BY main_payment_type
ORDER BY orders DESC;
