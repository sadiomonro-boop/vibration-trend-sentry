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
3. **Baseline.** The lowest of a trimmed early-window median (transient
   resistant), the 25th percentile of active readings, and a trimmed
   median of the first 8 readings (guaranteed pre-onset).
4. **Departure scan.** The first reading whose ~7-day time-smoothed
   value (centred rolling median, which kills daily/weekly cycles that
   a 3-reading median preserves) exceeds baseline + threshold (at
   least +17%, plus 15% of the late shift) *and* persists: the 7-day
   median stays elevated, and either the 21-day median stays elevated
   without repeated returns near baseline (step/rise) or a single
   strong multi-day run is followed by recovery (spike, including
   small +20-30% spikes with no comparable run anywhere later).
   Onsets that match an earlier sustained regime at the same level are
   rejected (recurring operating levels), and slow-decay transients
   right after a restart or a long gap are rejected.
5. **Rule C.** A departure found only in the last 2-5 elevated readings
   (counted raw, not smoothed), with under 7 days from the departure
   midpoint (from full active timestamps, glitches included) to the
   last reading, is `insufficient_data` — unless the tail returns to
   an earlier high regime, which does not trigger C.
6. **Shape.** Post-onset peak and late (last ~15%) medians decide:
   late returns toward baseline = `spike_recovery`; a rise needs BOTH
   late-vs-mid and late-vs-early gains on the smoothed series
   (a ramped step clears only the second) = `sustained_rise`;
   otherwise `step_stable`.
7. **Onset refinement.** For rises/steps, a two-line fit in value
   space over adaptive +/-25/50/100 day windows extrapolates the
   post-onset line back to the baseline level, recovering slow rises
   whose threshold crossing fires late. For steps, onset is the
   bracket midpoint where the median-3 series crosses the geometric
   mean of baseline and plateau (exact on the dev ramp step).
   Onset is the midpoint between the last pre-onset and first onset
   active readings.

## Verification

- House scorer on the 8 public dev examples: **8/8 (100 points)**.

| case | expected | got |
|---|---|---|
| dev-1 | sustained_rise @ 42.0869 | sustained_rise @ 39.085 |
| dev-2 | no_change | no_change |
| dev-3 | insufficient_data | insufficient_data |
| dev-4 | step_stable @ 74.088 | step_stable @ 74.088 |
| dev-5 | no_change | no_change |
| dev-6 | step_stable @ 50.9925 | step_stable @ 50.9925 |
| dev-7 | spike_recovery @ 38.9931 | spike_recovery @ 39.255 |
| dev-8 | no_change | no_change |

- 20 synthetic stress cases (gaps, glitches, restart transients,
  daily/weekly cycles, heavy tails, inactive floor periods, rule A/B/C
  edges) plus 5 hand-built rule edge cases: **19/20** pass; the only
  miss is the documented quadratic-rise case (see known limits).
  Round 3 also fixed the heavy-noise slow-rise case
  (rise-heavy-glitch, 43.255 vs truth 45) that round 1 missed.
- 9 critic probes (recurring levels, slow transient, ramp step, small
  spike, cycle + slow rise, low baselines, modest slow rise): **8/9**
  pass with exact onsets; the cycle + slow rise probe gets the label
  right but its onset 5.5 days late (see known limits).
- 5 round-2 critic probes (leading floor block, transient-masked
  spike, pre-step noise patch, dense spike + gap ×2): **5/5** pass
  (q1 `no_change`, q2 `spike_recovery @ 38.5`, q3 `step_stable @ 72.5`,
  q4 `spike_recovery @ 41.1667`, q4b `spike_recovery @ 38.5`).
- Determinism: two runs produce byte-identical outputs.
- Runtime: 0.42-0.72 s classify time on a 30,000-reading case
  (cap 1.2 s/case).

## Known limits

- A rise that accelerates from zero slope (quadratic) stays below the
  noise floor for its first week, so its onset is recovered late. Such
  a rise is not recoverable within the 4-day onset tolerance by any
  level-based method; the dev examples' rises are linear enough to
  cross the threshold within days of onset.
- A slow linear rise riding a strong daily cycle can fire late: the
  cycle troughs lift the 25th-percentile baseline slightly, and the
  time-smoothed series then crosses the threshold ~5 days after the
  true onset. The label is still correct; only the onset is late.
  (Three baseline variants were tried to fix this — global 10th
  percentile, early-window 25th percentile, first-half 25th
  percentile — each broke a dev example, so the spec's baseline
  was kept.)
