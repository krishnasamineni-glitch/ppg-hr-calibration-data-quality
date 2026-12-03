"""
calib_sets.py - calibration-set builders for the reviewer-requested control experiments.
Pure numpy. Only needs config.py. No TensorFlow.

Every arm uses a 300 s budget (C = 300 s), the same 8 s windows, the same test region
(t0 >= CAL_FRACTION * T + 8 s) and the same base model as the main study.
"""
import numpy as np
import config as C

GUARD = C.WIN_SEC


def geometry(t0):
    t1 = t0 + C.WIN_SEC
    total = float(t1[-1])
    cal_end = C.CAL_FRACTION * total
    test = np.where(t0 >= cal_end + GUARD)[0]
    return t1, total, cal_end, test


def _blocks(t0, t1, starts, block=C.BLOCK_SEC):
    idx = []
    for s in starts:
        idx.extend(np.where((t0 >= s) & (t1 <= s + block))[0])
    return np.array(sorted(set(idx)), int)


def contiguous_early(t0, calib=300):
    return np.where(t0 + C.WIN_SEC <= calib)[0]


def distributed_paper(t0, calib=300):
    t1, total, cal_end, _ = geometry(t0)
    n_max = int(round(calib / C.BLOCK_SEC))
    starts = np.linspace(0.0, cal_end - C.BLOCK_SEC, n_max)
    return _blocks(t0, t1, starts)


def contiguous_late(t0, calib=300):
    """One 300 s block that ends where the calibration region ends (closest to the test region)."""
    t1, total, cal_end, _ = geometry(t0)
    return np.where((t0 >= cal_end - calib) & (t1 <= cal_end))[0]


def contiguous_maxdiv(t0, act, calib=300, step=10.0):
    """One 300 s block inside the calibration region that contains the most activity labels."""
    t1, total, cal_end, _ = geometry(t0)
    best, best_n = None, -1
    for s in np.arange(0.0, cal_end - calib + 1e-6, step):
        idx = np.where((t0 >= s) & (t1 <= s + calib))[0]
        n = len(set(int(a) for a in act[idx] if a >= 0))
        if n > best_n:
            best, best_n = idx, n
    return best


def distributed_early(t0, calib=300, window=600.0):
    """Ten 30 s blocks spread over the first `window` seconds only (less temporal spread)."""
    t1, total, cal_end, _ = geometry(t0)
    n = int(round(calib / C.BLOCK_SEC))
    starts = np.linspace(0.0, min(window, cal_end) - C.BLOCK_SEC, n)
    return _blocks(t0, t1, starts)


def distributed_late(t0, calib=300, window=600.0):
    """Ten 30 s blocks spread over the last `window` seconds of the calibration region."""
    t1, total, cal_end, _ = geometry(t0)
    n = int(round(calib / C.BLOCK_SEC))
    starts = np.linspace(max(0.0, cal_end - window), cal_end - C.BLOCK_SEC, n)
    return _blocks(t0, t1, starts)


def distributed_matched_n(t0, n_target, calib=300):
    """Distributed blocks with exactly n_target windows (equal number of supervised windows)."""
    t1, total, cal_end, _ = geometry(t0)
    for n_blocks in range(10, 31):
        starts = np.linspace(0.0, cal_end - C.BLOCK_SEC, n_blocks)
        idx = _blocks(t0, t1, starts)
        if len(idx) >= n_target:
            break
    keep = np.unique(np.round(np.linspace(0, len(idx) - 1, n_target)).astype(int))
    return idx[keep]


def contiguous_matched_n(t0, n_target):
    """First n_target windows of the recording (equal number of supervised windows)."""
    return np.arange(min(n_target, len(t0)))


def all_arms(t0, act):
    """Return an ordered dict arm -> calibration indices for one subject."""
    arms = {}
    arms["contiguous_early"] = contiguous_early(t0)
    arms["distributed"] = distributed_paper(t0)
    arms["contiguous_late"] = contiguous_late(t0)
    arms["contiguous_maxdiv"] = contiguous_maxdiv(t0, act)
    arms["distributed_early600"] = distributed_early(t0)
    arms["distributed_late600"] = distributed_late(t0)
    arms["contiguous_matchedN"] = contiguous_matched_n(t0, len(arms["distributed"]))
    arms["distributed_matchedN"] = distributed_matched_n(t0, len(arms["contiguous_early"]))
    return arms


def _coverage(ts):
    """Length in seconds of the union of the 8 s windows that start at ts."""
    tot, end = 0.0, -1e9
    for t in ts:
        a, b = max(t, end), t + C.WIN_SEC
        if b > a: tot += b - a
        end = max(end, b)
    return float(tot)


def describe(t0, y, act, idx):
    """Quantities requested by the reviewers for one calibration set."""
    t1, total, cal_end, test = geometry(t0)
    if len(idx) == 0:
        return {}
    ts = np.sort(t0[idx])
    gaps = np.diff(ts)
    n_segments = 1 + int(np.sum(gaps > C.STEP_SEC + 1e-6))
    nonoverlap, last = 0, -1e9
    for t in ts:
        if t >= last + C.WIN_SEC - 1e-6:
            nonoverlap += 1
            last = t
    acts = [int(a) for a in act[idx] if a >= 0]
    return dict(n_windows=len(idx), n_unique_timestamps=len(np.unique(ts)),
                n_segments=n_segments, n_nonoverlapping=nonoverlap,
                selected_seconds=_coverage(ts),
                n_activities=len(set(acts)),
                activity_counts=";".join(f"{a}:{acts.count(a)}" for a in sorted(set(acts))),
                hr_mean=float(np.mean(y[idx])), hr_sd=float(np.std(y[idx], ddof=1)) if len(idx) > 1 else 0.0,
                hr_min=float(np.min(y[idx])), hr_max=float(np.max(y[idx])),
                mean_gap_to_test_s=float(t0[test[0]] - np.mean(t1[idx])))
