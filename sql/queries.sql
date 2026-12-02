-- Part A task 5: the four analysis queries, run from part_a.py against data/tataplay.db.
-- Every query uses only successful recharges (status = 'success').
-- Each query starts with a "-- name: <id>" line so part_a.py can split and run them one by one.

-- name: q1_revenue_by_plan
-- Revenue by plan: INNER JOIN recharges -> subscribers -> plans.
SELECT p.plan_name,
       SUM(r.amount_inr)               AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)     AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
JOIN subscribers s ON s.subscriber_id = r.subscriber_id
JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- name: q2_never_recharged
-- Subscribers with no successful recharge: LEFT JOIN and keep rows where the recharge key IS NULL.
SELECT s.subscriber_id, s.tenure_months, s.plan_id, s.city
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: q3_rank_within_city
-- Total successful recharge per subscriber, then RANK / DENSE_RANK / ROW_NUMBER side by side within each city.
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers s
    JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT city, subscriber_id, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                 AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                 AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)  AS row_num
FROM totals
ORDER BY city, row_num;

-- name: q4_running_total
-- Running total of successful recharges for subscriber TP00010.
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
