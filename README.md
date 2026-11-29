# Vibration Trend Classifier

Robust changepoint classifier for make.fun's "Vibration Trend Classification
and Onset Estimation" bounty. Pure Python 3.13 standard library, no network,
no dependencies. Reads one JSON line per case (`{"timestamps": [...],
"values": [...]}`) from `MAKEFUN_INPUT_DIR` and writes
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR`, same stem.

## Method

All decisions happen in log space with medians, so heavy tails, daily/weekly
cycles and uneven sampling cannot dominate:

1. **Active vs inactive.** Inactive floor readings form a tight low cluster
   separated from the active level by a large log gap; they are excluded
   from level estimation (but isolated low readings sandwiched between
   active ones still count as active glitch timestamps for rules A/B).
2. **Rules A/B first.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` regardless of shape.
3. **Baseline.** The lower of a trimmed early-window median (transient
   resistant) and the 25th percentile of active readings.
4. **Departure scan.** The first reading whose median-3 smoothed value
   exceeds baseline + threshold (at least +17%, plus 15% of the late
   shift) *and* persists: the 7-day median stays elevated, and either
   the 21-day median stays elevated without repeated returns to baseline
   (step/rise) or a single strong multi-day run is followed by recovery
   (spike). Restart transients, cycle peaks and noise clusters fail this.
5. **Rule C.** A departure found only in the last 2-5 elevated readings,
   with under 7 days from the departure midpoint to the last reading,
   is `insufficient_data`.
6. **Shape.** Post-onset early, peak and late medians decide:
   late returns toward baseline = `spike_recovery`; late still above
   early = `sustained_rise`; otherwise `step_stable`.
7. **Onset refinement.** For rises, the post-onset line (two-line fit in
   value space over +/-25 days) is extrapolated back to the baseline
   level, recovering slow rises whose threshold crossing fires late.
   Onset is the midpoint between the last pre-onset and first onset
   active readings.

## Verification

- House scorer on the 8 public dev examples: **8/8 (100 points)**.

| case | expected | got |
|---|---|---|
| dev-1 | sustained_rise @ 42.0869 | sustained_rise @ 42.0869 |
| dev-2 | no_change | no_change |
| dev-3 | insufficient_data | insufficient_data |
| dev-4 | step_stable @ 74.088 | step_stable @ 74.088 |
| dev-5 | no_change | no_change |
| dev-6 | step_stable @ 50.9925 | step_stable @ 50.385 |
| dev-7 | spike_recovery @ 38.9931 | spike_recovery @ 39.255 |
| dev-8 | no_change | no_change |

- 20 synthetic stress cases (gaps, glitches, restart transients,
  daily/weekly cycles, heavy tails, inactive floor periods, rule A/B/C
  edges) plus 5 hand-built rule edge cases: **17/20** pass outright
  (18/20 under the checker's real bracket rule); the two misses are
  documented hard cases in `BUILD-REPORT.json`.
- Determinism: two runs produce byte-identical outputs.
- Runtime: 0.21-0.48 s on a 30,000-reading case (cap 1.2 s/case).

## Known limits

- A rise that accelerates from zero slope (quadratic) stays below the
  noise floor for its first week, so its onset is recovered late. Such
  a rise is not recoverable within the 4-day onset tolerance by any
  level-based method; the dev examples' rises are linear enough to
  cross the threshold within days of onset.
- A no-change series combining 12% log noise, 5% heavy-tail jumps and
  8% drift can look like a late +20% step. The dev examples' no-change
  noise is far smaller (2-5%).
