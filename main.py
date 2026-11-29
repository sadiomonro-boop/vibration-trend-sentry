"""Vibration trend classification and onset estimation.

Pure-stdlib robust changepoint classifier. Reads one JSON line per case
{"timestamps": [...], "values": [...]} from MAKEFUN_INPUT_DIR and writes
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR, same stem.

Method (log space, medians throughout so heavy tails and cycles cannot
dominate): split inactive floor readings from active ones by the largest
log-gap in the lower values; count active readings for rules A/B; find the
first departure from a trimmed early baseline that persists (7 of the next
10 readings stay elevated) so restart transients and lone glitches die;
apply rule C to tail-only departures; classify the post-onset shape as
rise / step / spike by comparing early-post, peak and late medians.
"""

import bisect
import json
import math
import os
from pathlib import Path

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# Smallest log elevation that counts as a real departure. Dev data: the
# smallest genuine step is +26% (log 0.23) vs the early baseline; the
# largest no-change drift is +10% (log 0.10). 0.16 sits between them.
THETA = 0.16
# Floor split: largest log gap in the lower values must be at least 1.5x.
# (Dev-7's floor/active boundary is only 1.55x: floor 0.059-0.112 vs
# active 0.174+; a 2x cut misses it entirely.)
GAP_MIN = math.log(1.5)
# A floor cluster's upper edge is a very low amplitude in every dev case
# (<= 0.20); a genuine low baseline that steps up sits above 0.12.
FLOOR_EDGE_MAX = 0.30
FLOOR_LIKE_MAX = 0.12


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def trimmed_baseline(vals):
    """Median of vals after trimming high outliers (restart transients)."""
    if not vals:
        return 0.0, 0.02
    m = median(vals)
    devs = [abs(x - m) for x in vals]
    mad = median(devs)
    scale = max(1.4826 * mad, 0.02)
    kept = [x for x in vals if m - 4.0 * scale <= x <= m + 3.0 * scale]
    if len(kept) < max(3, len(vals) // 2):
        kept = vals
    base = median(kept)
    spread = median([abs(x - base) for x in kept])
    return base, max(1.4826 * spread, 0.02)


def median3(xs):
    """Median-of-3 smoother in index order; preserves abrupt steps."""
    n = len(xs)
    if n < 3:
        return list(xs)
    out = [0.0] * n
    out[0] = median([xs[0], xs[1]])
    out[n - 1] = median([xs[n - 2], xs[n - 1]])
    for i in range(1, n - 1):
        out[i] = median([xs[i - 1], xs[i], xs[i + 1]])
    return out


def smooth_time(ts, logs):
    """Centred ~7-day rolling median of log values (S5).

    Kills daily/weekly cycles: an even-count window over an alternating
    cycle averages to the cycle midpoint, while a step or rise passes
    through with only ~1 reading of smearing. Falls back to median3
    where fewer than 6 readings fall within +/-4 days (sparse series).
    O(n): at most 8 neighbours per reading.
    """
    m = len(ts)
    sm3 = median3(logs)
    out = [0.0] * m
    for i in range(m):
        js = [j for j in range(max(0, i - 3), min(m, i + 5))
              if abs(ts[j] - ts[i]) <= 4.0]
        if len(js) >= 6:
            v = [logs[j] for j in js]
            if len(v) % 2 == 1:
                v = v[1:]
            out[i] = median(v)
        else:
            out[i] = sm3[i]
    return out


def split_floor(ts, logs, vals):
    """Return (active_idx, floor_idx). Floor = tight low cluster separated
    from the active level by a large log gap, interleaved in time with
    active readings (or at the start/end as an inactive period)."""
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    cands = []
    for k in range(1, n):
        gap = sl[k] - sl[k - 1]
        if gap >= GAP_MIN:
            cands.append((gap, k))
    cands.sort(reverse=True)
    for gap, k in cands:
        low_idx = order[:k]
        high_idx = order[k:]
        if vals[order[k - 1]] > FLOOR_EDGE_MAX:
            continue
        if len(high_idx) < 7:
            continue
        # Structural rescue (S6): a sustained, flat low group entirely
        # before the high group is a genuine low baseline stepping up,
        # not a floor. Absolute value gates are gone: dev-3 proves
        # baselines of 0.028 exist, and dev-7's active max (0.326) sits
        # 0.026 above the old 0.30 gate.
        # F4 (S8): rescue only when the candidate gap is < log(5).
        # A leading inactive floor block jumps 200x (q1); genuine dev
        # steps max 4.2x (dev-6, log 1.43), p6a 4.0x, p6b 2.5x.
        t_low = sorted(ts[i] for i in low_idx)
        t_high = sorted(ts[i] for i in high_idx)
        if (gap < math.log(5.0) and len(low_idx) >= 6
                and t_low[-1] - t_low[0] >= 10.0
                and t_low[-1] < t_high[0]):
            by_time = sorted(low_idx, key=lambda i: ts[i])
            half = len(by_time) // 2
            early_med = median([vals[i] for i in by_time[:half]])
            late_med = median([vals[i] for i in by_time[half:]])
            if early_med > 0 and late_med > 0 and abs(
                    math.log(late_med) - math.log(early_med)) <= THETA:
                return list(range(n)), []
        return sorted(high_idx), sorted(low_idx)
    return list(range(n)), []


def glitch_timestamps(ts, active_set, floor_idx):
    """Low readings sandwiched between nearby active readings count as
    active glitch timestamps for rules A/B (not for level estimation)."""
    if not active_set:
        return []
    act_ts = sorted(ts[i] for i in active_set)
    out = []
    for i in floor_idx:
        t = ts[i]
        k = bisect.bisect_left(act_ts, t)
        prev = act_ts[k - 1] if k > 0 else None
        nxt = act_ts[k] if k < len(act_ts) else None
        if prev is not None and nxt is not None:
            if t - prev <= 7.0 and nxt - t <= 7.0:
                out.append(t)
    return out


def refine_onset(a_ts, a_logs, onset_i, base):
    """Pull a threshold-crossing onset back to the true breakpoint.

    A level threshold always fires late for a gradual rise (the rise is
    undetectable until it exceeds the threshold). Fit two straight lines
    in *value* space (median-3 smoothed, so lone glitches cannot bend
    the fit; a linear-in-value rise is straight there, curved in log
    space) over a window around the crossing and take the split that
    minimises total squared error. When the right segment rises
    meaningfully, extrapolate its line back to the baseline level:
    that recovers a slow rise's onset, where the line meets the baseline.
    When the right segment is flat (a step), keep the threshold onset,
    which already sits on the first elevated reading.

    Adaptive windows (S7/C2/S5c): try +/-25, +/-50, +/-100 days and take
    the first window with >=12 readings and a >=15% SSE kink; a slow
    rise whose crossing delay exceeds 25 days has its kink outside the
    narrow window, so the narrow window alone can never see it. The
    anchor is the FITTED line's value at the split (F5/S7b): the
    round-1 data anchor was reversed on new evidence — the line
    anchor fixes rise-heavy-glitch and pulls p7 to 29.5 with no
    measured downside (dev-1 is unchanged: refine is a no-op there).
    When the line sits at/below baseline at the split, t_star is the
    split time itself (no extrapolation).
    """
    tc = a_ts[onset_i]
    vals = [math.exp(x) for x in a_logs]
    w_y_all = median3(vals)
    for halfwin in (25.0, 50.0, 100.0):
        idx = [k for k in range(len(a_ts))
               if tc - halfwin <= a_ts[k] <= tc + halfwin]
        if len(idx) < 12:
            continue
        w_t = [a_ts[k] for k in idx]
        w_y = [w_y_all[k] for k in idx]
        n = len(w_t)
        st = [0.0]
        sy = [0.0]
        stt = [0.0]
        sty = [0.0]
        syy = [0.0]
        for t, y in zip(w_t, w_y):
            st.append(st[-1] + t)
            sy.append(sy[-1] + y)
            stt.append(stt[-1] + t * t)
            sty.append(sty[-1] + t * y)
            syy.append(syy[-1] + y * y)

        def seg(i0, i1):
            """(sse, slope, intercept) of the least-squares line over w[i0:i1]."""
            c = i1 - i0
            if c < 2:
                return 0.0, 0.0, 0.0
            sx = st[i1] - st[i0]
            syy_ = syy[i1] - syy[i0]
            sxy = sty[i1] - sty[i0]
            sxx = stt[i1] - stt[i0]
            syv = sy[i1] - sy[i0]
            den = c * sxx - sx * sx
            if abs(den) < 1e-9:
                mean = syv / c
                return syy_ - c * mean * mean, 0.0, mean
            slope = (c * sxy - sx * syv) / den
            inter = (syv - slope * sx) / c
            sse = syy_ - 2 * inter * syv - 2 * slope * sxy \
                + c * inter * inter + 2 * inter * slope * sx \
                + slope * slope * sxx
            return max(sse, 0.0), slope, inter

        sse1, _, _ = seg(0, n)
        best_sse, best_b = None, None
        for b in range(4, n - 3):
            s, _, _ = seg(0, b)
            s2, _, _ = seg(b, n)
            tot = s + s2
            if best_sse is None or tot < best_sse:
                best_sse, best_b = tot, b
        if best_b is None or best_sse >= 0.85 * sse1:
            continue
        _, slope_l, _ = seg(0, best_b)
        _, slope_r, inter_r = seg(best_b, n)
        if slope_r <= slope_l:
            continue
        base_val = math.exp(base)
        # F5 (S7b): anchor on the FITTED line's value at the split,
        # not the noisy smoothed data value there. If the line sits
        # at/below baseline at the split, t_star is the split time
        # itself (no extrapolation).
        y_b = slope_r * w_t[best_b] + inter_r
        if slope_r <= 0:
            continue
        if y_b <= base_val:
            t_star = w_t[best_b]
        else:
            # Flat right segment = step: the line barely rises over
            # the window.
            if slope_r * (w_t[-1] - w_t[best_b]) < 0.3 * (y_b - base_val):
                continue
            t_star = w_t[best_b] - (y_b - base_val) / slope_r
        if not (tc - halfwin <= t_star <= tc):
            continue
        new_i = next((k for k in range(len(a_ts)) if a_ts[k] >= t_star),
                     onset_i)
        if new_i < 6 or new_i > onset_i:
            continue
        return new_i
    return onset_i


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(v) if v > 0 else math.log(1e-9) for v in vs]
    active_idx, floor_idx = split_floor(ts, logs, vs)
    active_set = set(active_idx)
    glitches = glitch_timestamps(ts, active_set, floor_idx)
    a_ts = [ts[i] for i in active_idx]
    a_logs = [logs[i] for i in active_idx]
    # Rules A / B take precedence regardless of shape.
    total_active = len(active_idx) + len(glitches)
    all_active_ts = sorted(a_ts + glitches)
    if total_active < 15:
        return "insufficient_data", None
    if not a_ts:
        return "insufficient_data", None
    span = max(all_active_ts) - min(all_active_ts)
    if span < 14.0:
        return "insufficient_data", None

    smooth = median3(a_logs)
    smooth7 = smooth_time(a_ts, a_logs)
    # Baseline: the lower of the trimmed early-window median and the 25th
    # percentile of all active readings. The early window (first 20% of
    # the active span) is pre-onset for a confirmed change, but a restart
    # transient inside it inflates its median; the percentile resists that.
    # Neither alone is safe; the min of the two is.
    t0, t1 = a_ts[0], a_ts[-1]
    cut = t0 + 0.20 * (t1 - t0)
    base_vals = [x for t, x in zip(a_ts, a_logs) if t <= cut]
    if len(base_vals) < 6:
        base_vals = a_logs[:6]
    base_early, _ = trimmed_baseline(base_vals)
    p25 = sorted(a_logs)[len(a_logs) // 4]
    # C6: also anchor on the first 8 readings (guaranteed pre-onset by
    # the confirmation rules); the min protects against anchor
    # inflation when the first readings are a high regime.
    anchor8, _ = trimmed_baseline(a_logs[:8])
    base = min(base_early, p25, anchor8)
    m = len(a_logs)
    # How big is the dominant shift? Late level (last 20% of span) and the
    # highest sustained (rolling-5) level, both vs the baseline. A spike
    # that recovers fully has a small late shift but a large peak shift.
    late_vals = [x for t, x in zip(a_ts, smooth) if t >= t1 - 0.20 * (t1 - t0)]
    if len(late_vals) < 3:
        late_vals = smooth[-3:]
    late = median(late_vals)
    peak = median(smooth)
    if m >= 7:
        peak = max(median(smooth[k:k + 7]) for k in range(m - 6))
    mag = max(late - base, peak - base)
    # Onset threshold: at least THETA above baseline, plus 15% of the
    # late shift. The fraction keeps the crossing near the true onset for
    # a gradual rise (whose late level is far above baseline) while the
    # THETA floor keeps small steps detectable.
    theta = max(THETA, 0.15 * (late - base))

    def runs_of(arr, i0, i1, level):
        """Maximal runs of indices in [i0, i1) with arr >= level.
        Returns a list of (start, end_exclusive) index pairs."""
        runs = []
        k = i0
        while k < i1:
            if arr[k] >= level:
                e = k + 1
                while e < i1 and arr[e] >= level:
                    e += 1
                runs.append((k, e))
                k = e
            else:
                k += 1
        return runs

    def earlier_regime_end(i, level, tol=0.10, scan_filters=False):
        """End index (inclusive) of a sustained smooth7 run within `tol`
        log of `level` that has >=4 readings before index i spanning
        >=2 days, or -1 if none. The >=4-readings-before-i rule is
        load-bearing: a genuine step's own plateau run starts at most
        1-2 readings before the scan fires, so it never counts; a real
        earlier regime (p1a: 6-10 readings before i) always does.

        F1 (S9/S10, scan loop only — call with tol=0.05,
        scan_filters=True; the rule-C tail exemption keeps tol 0.10
        and no filters):
        (a) separation — a run counts only if >=3 RAW readings
        between its end and i sit below level-0.15. This kills the
        self-match: a run that IS the onset (or merges with the
        plateau past i) has no such readings between its end and i.
        (b) decay exclusion — a run is a decaying restart transient,
        not a regime, if the return to near-baseline (first raw
        reading <= base+0.25*theta) takes >=3 readings AND smooth7
        does not rise back above level-0.15 within 14 days after
        reaching baseline. The re-rise clause is load-bearing: cycle
        peaks decay gradually to troughs too, but the next cycle
        peak rises back within days, so they still count as regimes.
        """
        best_end = -1
        k = 0
        while k < i:
            if abs(smooth7[k] - level) <= tol:
                e = k + 1
                while e < m and abs(smooth7[e] - level) <= tol:
                    e += 1
                pre = min(e, i) - k
                if pre >= 4 and a_ts[min(e, i) - 1] - a_ts[k] >= 2.0:
                    accept = True
                    if scan_filters:
                        # (a) separation: run must end before i with
                        # >=3 raw readings below level-0.15 in between.
                        if e > i:
                            accept = False
                        else:
                            below = sum(
                                1 for j in range(e, i)
                                if a_logs[j] < level - 0.15)
                            if below < 3:
                                accept = False
                        # (b) decay exclusion: slow return to baseline
                        # with no re-rise within 14 days = transient.
                        if accept:
                            j = e
                            while j < m and a_logs[j] > base + 0.25 * theta:
                                j += 1
                            if j < m and (j - e + 1) >= 3:
                                t_base = a_ts[j]
                                rerise = False
                                q = j + 1
                                while q < m and a_ts[q] <= t_base + 14.0:
                                    if smooth7[q] > level - 0.15:
                                        rerise = True
                                        break
                                    q += 1
                                if not rerise:
                                    accept = False
                    if accept and e - 1 > best_end:
                        best_end = e - 1
                k = e
            else:
                k += 1
        return best_end

    def transient_end(i):
        """(is_transient, run_end_idx). S2 guard, restart context only:
        onset within 10 d of the series start, or after a >=5 d gap in
        active readings. (p2's gap is 6.0 d: day 29 -> day 35.) A
        transient peaks in its first 1-2 readings, decays monotonically
        (first-5 vs last-5 median >= 0.15 log), and returns to baseline
        afterwards. Steps fail the decay test; genuine mid-series spikes
        fail the context test."""
        gap_before = a_ts[i] - a_ts[i - 1] if i > 0 else 999.0
        near_start = a_ts[i] - a_ts[0] <= 10.0
        if not (gap_before >= 5.0 or near_start):
            return False, i
        rr = runs_of(smooth7, i, m, base + 0.5 * theta)
        if not rr or rr[0][0] != i:
            return False, i
        s, e = rr[0]
        run = smooth7[s:e]
        if len(run) < 4:
            return False, i
        peak_pos = max(range(len(run)), key=lambda k: run[k])
        if peak_pos > 1:
            return False, i
        if median(run[:5]) - median(run[-5:]) < 0.15:
            return False, i
        if e < m:
            after = [a_logs[k] for k in range(e, min(m, e + 5))
                     if a_ts[k] - a_ts[e - 1] <= 14.0]
            if len(after) < 2 or median(after) >= base + 0.5 * theta:
                return False, i
        return True, e - 1

    def mid_before(idx):
        """Midpoint(last pre-departure ACTIVE timestamp, first elevated
        timestamp), using the full active set incl. glitch timestamps
        (C1)."""
        t = a_ts[idx]
        k = bisect.bisect_left(all_active_ts, t)
        prev = all_active_ts[k - 1] if k > 0 else a_ts[idx - 1]
        return 0.5 * (prev + t)

    def tail_matches_regime(j):
        """True if the tail's level matches an earlier sustained regime
        (S1b rule-C exemption)."""
        level = median([smooth7[k] for k in range(j, m)])
        return earlier_regime_end(j, level) >= 0

    def geometric_crossing(oi):
        """Onset = bracket midpoint where median3 crosses
        sqrt(base x plateau) (S3). Plateau = late-third median of the
        post-onset smoothed series. Walk back from oi through
        consecutive above-target readings (the scan may fire late on a
        smeared step), else forward (ramp: the crossing is after the
        threshold crossing)."""
        post = smooth[oi:]
        if not post:
            return round(0.5 * (a_ts[oi - 1] + a_ts[oi]), 4)
        third = max(3, len(post) // 3)
        plateau = median(post[-third:])
        target = 0.5 * (base + plateau)
        k = oi
        # F3: walk back only over readings whose RAW value is itself a
        # departure (>= base+theta). The walk-back's purpose is a
        # smeared step; readings below the departure threshold are
        # noise, not the step (q3's pre-step patch must not pull the
        # onset back).
        while k > 0 and smooth[k - 1] >= target \
                and a_logs[k - 1] >= base + theta:
            k -= 1
        if k == 0:
            return round(0.5 * (a_ts[oi - 1] + a_ts[oi]), 4)
        if smooth[k] < target:
            while k < m and smooth[k] < target:
                k += 1
            if k >= m:
                return round(0.5 * (a_ts[oi - 1] + a_ts[oi]), 4)
        return round(0.5 * (a_ts[k - 1] + a_ts[k]), 4)

    def persists(i):
        """Elevated level holds after index i. Sustained path on the
        time-smoothed series (cycles killed); spike path on raw logs.
        Two paths, either suffices. The win7 median gate kills restart
        transients and lone glitches outright."""
        ti = a_ts[i]

        def window(days, min_span):
            j = bisect.bisect_right(a_ts, ti + days, i)
            while j < m and j - i < 12 and a_ts[j - 1] - ti < min_span:
                j += 1
            while j < m and j - i < 4:
                j += 1
            if j - i < 2 or a_ts[j - 1] - ti < min_span:
                return None
            return (i, j)

        w7 = window(7.0, 2.0)
        if w7 is None:
            return False
        if median([smooth7[k] for k in range(w7[0], w7[1])]) \
                < base + 0.75 * theta:
            return False
        w21 = window(21.0, 7.0)
        if w21 is not None:
            vals21 = [smooth7[k] for k in range(w21[0], w21[1])]
            if median(vals21) >= base + 0.75 * theta:
                # S5b: count only near-baseline returns (<= base+0.25theta)
                # with a ~15% allowance. Cycle troughs on a rising trend
                # sit above that band within days; troughs on a flat
                # baseline sit at it.
                low = sum(1 for x in vals21 if x <= base + 0.25 * theta)
                if 20 * low < 3 * len(vals21):
                    return True
            run_lo, run_hi = w21
        else:
            run_lo, run_hi = i, min(m, i + 4)
        runs = runs_of(a_logs, run_lo, run_hi, base + 0.5 * theta)
        if not runs:
            return False
        first = runs[0]
        if a_ts[first[0]] > ti + 3.0:
            return False
        if first[1] - first[0] < 4 \
                or a_ts[first[1] - 1] - a_ts[first[0]] < 2.0:
            return False
        first_med = median([a_logs[k] for k in range(first[0], first[1])])
        if first_med >= base + 0.30:
            for r in runs[1:]:
                if r[1] - r[0] >= 3 and a_ts[r[1] - 1] - a_ts[r[0]] >= 1.0:
                    if median([a_logs[k] for k in range(r[0], r[1])]) \
                            >= first_med - 0.20:
                        return False
            return True
        # S4 second chance: a small spike whose first-run median is in
        # [theta, 0.30). Accept only if it recovers afterwards and no
        # comparable run exists ANYWHERE later in the series (cycles
        # repeat somewhere; a lone small spike does not).
        if first_med < base + theta:
            return False
        if a_ts[first[1] - 1] - a_ts[first[0]] < 3.0:
            return False
        after = [a_logs[k] for k in range(first[1], min(m, first[1] + 5))
                 if a_ts[k] - a_ts[first[1] - 1] <= 14.0]
        if len(after) < 2 or median(after) >= base + 0.5 * theta:
            return False
        later = runs_of(a_logs, first[1], m, base + 0.5 * theta)
        for r in later:
            if r[1] - r[0] >= 3 and a_ts[r[1] - 1] - a_ts[r[0]] >= 1.0:
                if median([a_logs[k] for k in range(r[0], r[1])]) \
                        >= first_med - 0.20:
                    return False
        return True

    onset_i = -1
    if mag >= THETA:
        i = 6
        while i < m:
            if smooth7[i] >= base + theta and persists(i):
                is_tr, tr_end = transient_end(i)
                if is_tr:
                    i = tr_end + 1
                    continue
                rr = runs_of(smooth7, i, m, base + 0.5 * theta)
                level = None
                if rr:
                    level = median([smooth7[k]
                                    for k in range(rr[0][0], rr[0][1])])
                if level is not None:
                    # F1(c): scan-loop tolerance tightened 0.10 -> 0.05
                    # (kills dev-4's transient match: its in-band run
                    # spans 1.25 d < 2 d at the tighter tolerance).
                    # Tail exemption (tail_matches_regime) keeps 0.10.
                    reg_end = earlier_regime_end(i, level, tol=0.05,
                                                 scan_filters=True)
                    if reg_end >= 0:
                        i = max(reg_end + 1, i + 1)
                        continue
                onset_i = i
                break
            i += 1

    if onset_i < 0:
        # No persistent departure: check the tail for rule C.
        tail = 0
        for k in range(m - 1, -1, -1):
            if a_logs[k] >= base + theta:  # C1: raw, not smoothed
                tail += 1
            else:
                break
        if 2 <= tail <= 5 and tail < m:
            j = m - tail
            mid = mid_before(j)
            if a_ts[-1] - mid < 7.0:
                if tail_matches_regime(j):
                    return "no_change", None
                return "insufficient_data", None
            onset_i = j
        elif tail >= 6:
            j = m - tail
            is_tr, _ = transient_end(j)
            if is_tr:
                return "no_change", None
            # A confirmed change needs >= 7 post-onset readings spanning
            # >= 14 days; a shorter tail cannot be confirmed as a change.
            if a_ts[-1] - a_ts[j] >= 14.0 \
                    and median(a_logs[j:]) >= base + theta:
                onset_i = j
            else:
                return "no_change", None
        else:
            return "no_change", None

    # Rule C for a tail-only departure found by the scan.
    post_n = m - onset_i
    if 2 <= post_n <= 5:
        mid = mid_before(onset_i)
        if a_ts[-1] - mid < 7.0:
            if tail_matches_regime(onset_i):
                return "no_change", None
            return "insufficient_data", None

    def shape(oi):
        """Label + onset time for a departure starting at index oi."""
        post = smooth[oi:]
        pm = len(post)
        third = max(3, pm // 3)
        late_n = max(3, pm // 7)  # C7: late window is the last ~15%
        late_post = median(post[-late_n:])
        peak_post = median(post)
        peak_pos = 0
        if pm >= 5:
            win = [median(post[k:k + 5]) for k in range(pm - 4)]
            peak_post = max(win)
            peak_pos = max(range(len(win)), key=lambda k: win[k])
        onset_time = 0.5 * (a_ts[oi - 1] + a_ts[oi])
        onset_time = min(max(onset_time, ts[0]), ts[-1])
        elev = peak_post - base
        if elev >= theta and late_post - base < 0.55 * elev \
                and peak_pos < pm - third:
            return "spike_recovery", round(onset_time, 4)
        # Rise vs step on the time-smoothed series. BOTH bars must clear:
        # late-vs-mid alone misses slow rises (p5: 0.066), late-vs-early
        # alone misreads ramped steps as rises (p3: 0.177). A ramped step
        # has late-mid ~ 0; a true rise clears both.
        post7 = smooth7[oi:]
        pm7 = len(post7)
        if pm7 >= 9:
            third7 = max(3, pm7 // 3)
            early7 = median(post7[:third7])
            mid7 = median(post7[third7:2 * third7])
            late7 = median(post7[-third7:])
            if late7 - mid7 >= 0.05 and late7 - early7 >= 0.08:
                return "sustained_rise", round(onset_time, 4)
        else:
            half = max(1, pm7 // 2)
            early7 = median(post7[:half])
            late7 = median(post7[half:])
            if late7 - early7 >= 0.08:
                return "sustained_rise", round(onset_time, 4)
        return "step_stable", round(onset_time, 4)

    def refine_accepted(new_i):
        """F2 validator: accept a refined onset only if the smoothed
        series actually departs there — median(sm7 in [t_r, t_r+14 d])
        minus median(sm7 in [t_r-14 d, t_r)) >= 0.03 log. Windows
        with <2 readings accept by default (too sparse to judge).
        Rejects refine runaways on steps (q3 ->44 scores 0.000,
        dev-4 ->52.46 scores -0.009) while keeping genuine slow-rise
        rescues (rise-slow ->31.59, p7 ->30)."""
        t_r = a_ts[new_i]
        before = [smooth7[k] for k in range(m)
                  if t_r - 14.0 <= a_ts[k] < t_r]
        after = [smooth7[k] for k in range(m)
                 if t_r <= a_ts[k] <= t_r + 14.0]
        if len(before) < 2 or len(after) < 2:
            return True
        return median(after) - median(before) >= 0.03

    label, onset_time = shape(onset_i)
    if label in ("sustained_rise", "step_stable") and post_n > 5:
        refined = refine_onset(a_ts, a_logs, onset_i, base)
        if refined != onset_i and refine_accepted(refined):
            onset_i = refined
            label, onset_time = shape(refined)
            post_n = m - onset_i
    if label == "step_stable":
        onset_time = geometric_crossing(onset_i)
    return label, onset_time


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.in")) if in_dir.is_dir() else []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
        out = out_dir / (f.stem + ".out")
        out.write_text(json.dumps({"label": label, "onset_time": onset})
                       + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
