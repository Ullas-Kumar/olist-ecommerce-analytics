-- Q4. Late-delivery rate by purchase month.
SELECT purchase_month,
       COUNT(*)                          AS delivered_orders,
       SUM(is_late)                      AS late_orders,
       ROUND(100.0 * AVG(is_late), 1)    AS late_rate_pct
FROM orders_clean
WHERE order_status = 'delivered' AND delivered_ts IS NOT NULL
  AND purchase_month BETWEEN '2017-01' AND '2018-08'
GROUP BY purchase_month
ORDER BY purchase_month;
