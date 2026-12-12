-- Q2. Top 15 product categories by revenue (item grain is correct here:
-- each item belongs to exactly one category).
SELECT COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
       COUNT(DISTINCT i.order_id)        AS orders,
       COUNT(*)                          AS items_sold,
       ROUND(SUM(i.price), 2)            AS revenue,
       ROUND(AVG(i.price), 2)            AS avg_item_price
FROM order_items i
JOIN orders o               USING (order_id)
LEFT JOIN products p        USING (product_id)
LEFT JOIN category_translation t USING (product_category_name)
WHERE o.order_status NOT IN ('canceled', 'unavailable')
GROUP BY category
ORDER BY revenue DESC
LIMIT 15;
