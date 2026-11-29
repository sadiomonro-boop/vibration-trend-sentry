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


def split_floor(ts, logs, vals):
    """Return (active_idx, floor_idx). Floor = tight low cluster separated
    from the active level by a large log gap, interleaved in time with
    active readings (or at the start/end as an inactive period)."""
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    limit = max(2, int(math.ceil(0.70 * n)))
    best_k, best_gap = -1, 0.0
    for k in range(1, limit):
        gap = sl[k] - sl[k - 1]
        if gap > best_gap:
            best_gap, best_k = gap, k
    if best_k < 0 or best_gap < GAP_MIN:
        return list(range(n)), []
    low_idx = order[:best_k]
    high_idx = order[best_k:]
    if vals[order[best_k - 1]] > FLOOR_EDGE_MAX:
        return list(range(n)), []
    # A low group entirely before the high group, with a high group that
    # qualifies on its own and a low median above classic floor level, is
    # a low baseline stepping up -- not a floor. Otherwise keep the split.
    t_low = [ts[i] for i in low_idx]
    t_high = [ts[i] for i in high_idx]
    low_median = median([vals[i] for i in low_idx])
    if (max(t_low) < min(t_high) and len(high_idx) >= 15
            and max(t_high) - min(t_high) >= 14.0
            and low_median > FLOOR_LIKE_MAX):
        return list(range(n)), []
    active = sorted(high_idx)
    floor = sorted(low_idx)
    return active, floor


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
    space) over a +/-25 day window around the crossing and take the
    split that minimises total squared error. When the right segment
    rises meaningfully, extrapolate its line back to the baseline level:
    that recovers a slow rise's onset, where the line meets the baseline.
    When the right segment is flat (a step), keep the threshold onset,
    which already sits on the first elevated reading.
    """
    tc = a_ts[onset_i]
    idx = [k for k in range(len(a_ts)) if tc - 25.0 <= a_ts[k] <= tc + 25.0]
    if len(idx) < 12:
        return onset_i
    w_t = [a_ts[k] for k in idx]
    vals = [math.exp(x) for x in a_logs]
    w_y = median3(vals)
    w_y = [w_y[k] for k in idx]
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
        return onset_i
    _, slope_l, _ = seg(0, best_b)
    _, slope_r, inter_r = seg(best_b, n)
    if slope_r <= slope_l:
        return onset_i
    base_val = math.exp(base)
    # Anchor on the smoothed data value at the split, not the fitted
    # line's value there: with noisy data the line can sit below the
    # baseline at the split even while the data is clearly above it.
    y_b = w_y[best_b]
    if slope_r <= 0 or y_b <= base_val:
        return onset_i
    # Flat right segment = step: the line barely rises over the window.
    if slope_r * (w_t[-1] - w_t[best_b]) < 0.3 * (y_b - base_val):
        return onset_i
    t_star = w_t[best_b] - (y_b - base_val) / slope_r
    if not (tc - 25.0 <= t_star <= tc):
        return onset_i
    new_i = next((k for k in range(len(a_ts)) if a_ts[k] >= t_star),
                 onset_i)
    if new_i < 6 or new_i > onset_i:
        return onset_i
    return new_i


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
    all_active_ts = a_ts + glitches
    if total_active < 15:
        return "insufficient_data", None
    if not a_ts:
        return "insufficient_data", None
    span = max(all_active_ts) - min(all_active_ts)
    if span < 14.0:
        return "insufficient_data", None

    smooth = median3(a_logs)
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
    base = min(base_early, p25)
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

    def persists(i):
        """Elevated level holds after index i (kills transients, cycles
        and noise clusters). Two paths, either suffices:
        (1) sustained: the median of readings within 21 days after i
        stays elevated -- a step or a rise, and a cycle peak fails it
        because a 3-week window holds several cycle periods at the mean;
        (2) spike: exactly one run of elevated readings in that window,
        multi-reading and multi-day, after which readings return toward
        baseline -- so a spike followed by a long gap still passes.
        Both paths first require the 7-day median to be elevated, which
        kills restart transients (brief rise, quick decay) outright."""
        ti = a_ts[i]
        # Window helper: readings within `days` after i, extended until
        # they span at least `min_span` days (a dense burst at the very
        # end must not stand in for a week of data) and number at least
        # four when the series continues. Returns [] when the series
        # ends before the span is covered: persistence cannot be
        # confirmed that close to the end.
        def window(days, min_span):
            j = bisect.bisect_right(a_ts, ti + days, i)
            while j < m and j - i < 12 and a_ts[j - 1] - ti < min_span:
                j += 1
            while j < m and j - i < 4:
                j += 1
            if j - i < 2 or a_ts[j - 1] - ti < min_span:
                return []
            return list(zip(a_ts[i:j], a_logs[i:j]))

        win7 = window(7.0, 2.0)
        if not win7:
            return False
        if median([x for _, x in win7]) < base + 0.75 * theta:
            return False
        win21 = window(21.0, 7.0)
        if win21:
            win21_vals = [x for _, x in win21]
            if median(win21_vals) >= base + 0.75 * theta:
                # Sustained only if readings do not keep returning to
                # baseline: a cycle's peaks fill a window's median while
                # its troughs keep coming back; a step or rise never does.
                low = sum(1 for x in win21_vals if x <= base + 0.5 * theta)
                if 4 * low < len(win21_vals):
                    return True
        else:
            win21 = list(zip(a_ts[i:i + 4], a_logs[i:i + 4]))
        runs = []
        cur = []
        for t, x in win21:
            if x >= base + 0.5 * theta:
                cur.append((t, x))
            else:
                if cur:
                    runs.append(cur)
                    cur = []
        if cur:
            runs.append(cur)
        # Spike path: the first run is a strong multi-reading, multi-day
        # elevation, and no later run is comparable to it. Recovery
        # readings hover near the elevation boundary and fragment into
        # tiny runs; those are not comparable (their median sits far
        # below the first run's). A cycle, by contrast, repeats a peak
        # as strong as the first within three weeks.
        if not runs:
            return False
        first = runs[0]
        if len(first) < 4 or first[-1][0] - first[0][0] < 2.0 \
                or first[0][0] > ti + 3.0:
            return False
        first_med = median([x for _, x in first])
        # A genuine spike towers over the baseline (dev-7: +90-190%);
        # a cycle peak is only ~+20%. The bar sits between them.
        if first_med < base + 0.30:
            return False
        for r in runs[1:]:
            if len(r) >= 3 and r[-1][0] - r[0][0] >= 1.0:
                if median([x for _, x in r]) >= first_med - 0.20:
                    return False
        return True

    onset_i = -1
    if mag >= THETA:
        for i in range(6, m):
            if smooth[i] >= base + theta and persists(i):
                onset_i = i
                break

    if onset_i < 0:
        # No persistent departure: check the tail for rule C.
        tail = 0
        for i in range(m - 1, -1, -1):
            if smooth[i] >= base + theta:
                tail += 1
            else:
                break
        if 2 <= tail <= 5 and tail < m:
            j = m - tail
            mid = 0.5 * (a_ts[j - 1] + a_ts[j])
            if a_ts[-1] - mid < 7.0:
                return "insufficient_data", None
            onset_i = j
        elif tail >= 6:
            j = m - tail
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
        mid = 0.5 * (a_ts[onset_i - 1] + a_ts[onset_i])
        if a_ts[-1] - mid < 7.0:
            return "insufficient_data", None

    def shape(oi):
        """Label + onset time for a departure starting at index oi."""
        post = smooth[oi:]
        pm = len(post)
        third = max(3, pm // 3)
        early = median(post[:third])
        late_post = median(post[-third:])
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
        if late_post - early >= 0.15:
            return "sustained_rise", round(onset_time, 4)
        return "step_stable", round(onset_time, 4)

    label, onset_time = shape(onset_i)
    if label in ("sustained_rise", "step_stable") and post_n > 5:
        refined = refine_onset(a_ts, a_logs, onset_i, base)
        if refined != onset_i:
            label, onset_time = shape(refined)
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
