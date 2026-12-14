WITH counts AS MATERIALIZED (
  SELECT role, w, cat, COUNT(*)::DOUBLE cnt
  FROM events
  GROUP BY role, w, cat
),

totals AS (
  SELECT role, w, SUM(cnt) n
  FROM counts
  GROUP BY role, w
),

reference_counts AS (
  SELECT cat, SUM(cnt) r
  FROM counts
  WHERE role = 'ref'
  GROUP BY cat
),

reference_total AS (
  SELECT SUM(r) r_total
  FROM reference_counts
),

reference_q AS (
  SELECT cat,
    (r + $tau / $category_count)
      / ((SELECT r_total FROM reference_total) + $tau) q
  FROM reference_counts
),

observed AS MATERIALIZED (
  SELECT c.role, c.w, c.cat, c.cnt / t.n p,
    COALESCE(
      q.q,
      ($tau / $category_count)
        / ((SELECT r_total FROM reference_total) + $tau)
    ) q
  FROM counts c
  JOIN totals t USING (role, w)
  LEFT JOIN reference_q q USING (cat)
  WHERE c.role IN ('cal', 'test')
),

scored_raw AS MATERIALIZED (
  SELECT role, w, GREATEST(SUM(p * p / q) - 1.0, 0.0) score
  FROM observed
  GROUP BY role, w
),

scored AS MATERIALIZED (
  SELECT role, w, score,
    ROUND(score, $score_key_decimals) score_key
  FROM scored_raw
),

ranked AS (
  SELECT w, cat, (p - q) * (p - q) / q cell,
    ROW_NUMBER() OVER (
      PARTITION BY w
      ORDER BY (p - q) * (p - q) / q DESC, cat
    ) driver_rank
  FROM observed
  WHERE role = 'test' AND p > q
),

top_drivers AS (
  SELECT w, cat, cell, driver_rank
  FROM ranked
  WHERE driver_rank <= $top_k
),

calibration AS (
  SELECT score_key calibration_score_key
  FROM scored
  WHERE role = 'cal'
),

test_scores AS (
  SELECT w, score,
    (1.0 + (SELECT COUNT(*) FROM calibration
      WHERE calibration_score_key >= scored.score_key))
      / ((SELECT COUNT(*) FROM calibration) + 1.0) p_value
  FROM scored
  WHERE role = 'test'
)

SELECT s.w, s.score, s.p_value,
  s.p_value <= $alpha is_alert,
  d.cat, d.cell, d.driver_rank
FROM test_scores s
LEFT JOIN top_drivers d USING (w)
ORDER BY s.w, d.driver_rank;
