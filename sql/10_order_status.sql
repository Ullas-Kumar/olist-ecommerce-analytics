-- Q10. Order status breakdown.
SELECT order_status,
       COUNT(*)                                              AS orders,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)    AS pct
FROM orders_clean
GROUP BY order_status
ORDER BY orders DESC;
