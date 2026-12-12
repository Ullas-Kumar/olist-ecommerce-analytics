-- Q1. Monthly orders, revenue and average order value.
-- Revenue = product price + freight, excluding canceled/unavailable orders.
-- Window trimmed to 2017-01 .. 2018-08: the months before and after are near-empty.
SELECT purchase_month,
       COUNT(*)                                        AS orders,
       ROUND(SUM(items_value + freight_value), 2)      AS revenue,
       ROUND(AVG(items_value + freight_value), 2)      AS avg_order_value
FROM orders_clean
WHERE order_status NOT IN ('canceled', 'unavailable')
  AND items_value IS NOT NULL
  AND purchase_month BETWEEN '2017-01' AND '2018-08'
GROUP BY purchase_month
ORDER BY purchase_month;
