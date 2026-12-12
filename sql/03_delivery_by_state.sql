-- Q3. Delivery time, promised window and late rate by customer state.
SELECT customer_state,
       COUNT(*)                          AS delivered_orders,
       ROUND(AVG(delivery_days), 1)      AS avg_delivery_days,
       ROUND(AVG(promised_days), 1)      AS avg_promised_days,
       ROUND(100.0 * AVG(is_late), 1)    AS late_rate_pct
FROM orders_clean
WHERE order_status = 'delivered' AND delivered_ts IS NOT NULL
GROUP BY customer_state
ORDER BY avg_delivery_days DESC;
