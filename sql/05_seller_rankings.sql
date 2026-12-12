-- Q5. Top 20 sellers by revenue (min. 50 orders), with late rate and review score.
-- Per-seller-per-order first, so a multi-item order counts once per seller.
WITH seller_orders AS (
    SELECT i.seller_id, i.order_id,
           SUM(i.price) AS revenue
    FROM order_items i
    GROUP BY i.seller_id, i.order_id
)
SELECT so.seller_id,
       s.seller_state,
       COUNT(*)                                  AS orders,
       ROUND(SUM(so.revenue), 2)                 AS revenue,
       ROUND(100.0 * AVG(oc.is_late), 1)         AS late_rate_pct,
       ROUND(AVG(oc.review_score), 2)            AS avg_review
FROM seller_orders so
JOIN sellers s       USING (seller_id)
JOIN orders_clean oc USING (order_id)
WHERE oc.order_status NOT IN ('canceled', 'unavailable')
GROUP BY so.seller_id, s.seller_state
HAVING COUNT(*) >= 50
ORDER BY revenue DESC
LIMIT 20;
