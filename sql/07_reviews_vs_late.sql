-- Q7. How lateness affects review scores.
SELECT CASE is_late WHEN 1 THEN 'late' ELSE 'on time' END    AS delivery,
       COUNT(*)                                              AS orders,
       ROUND(AVG(review_score), 2)                           AS avg_review,
       ROUND(100.0 * AVG(review_score <= 2), 1)              AS pct_1_or_2_stars
FROM orders_clean
WHERE order_status = 'delivered' AND is_late IS NOT NULL AND review_score IS NOT NULL
GROUP BY is_late;
