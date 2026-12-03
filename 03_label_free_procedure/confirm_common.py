"""
confirm_common.py - shared, PRE-REGISTERED settings and helpers of confirmation study C.

Everything that defines the experiment (partition, calibration arms, operators, statistics) is fixed here and in
PREREGISTRATION.md before any data of WESAD or any BeliefPPG model is looked at. Do not edit after the first run;
any change must be logged as a deviation in DEVIATIONS.md.
"""
import os, json, pickle, hashlib, time
import numpy as np

# ----------------------------------------------------------------------------- pre-registered constants
WIN_SEC, STEP_SEC, FS = 8, 2, 64             # windows of 8 s with 2 s hop, model input at 64 Hz
WIN_LEN, STEP_LEN = WIN_SEC * FS, STEP_SEC * FS
RHO, GUARD = 0.5, 8.0                        # calibration region = first half, guard of one window before the test region
CALIB = 300.0                                # selected signal duration of every calibration arm (s)
BLOCK, K_BLOCKS = 30.0, 10                   # distributed blocks
HR_VALID = (30.0, 240.0)
ARMS = ["contiguous_early", "distributed", "contiguous_late", "early_hrmatched", "early_active", "hr_coverage"]
ORACLE_ARMS = {"early_hrmatched"}
SEEDS_RESNET = {42: 42, 1: 1000, 123: 123000}  # training seed -> personalization seed (same as the main study)

WESAD_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]
DALIA_SUBJECTS = [f"S{i}" for i in range(1, 16)]
WESAD_LABELS = {0: "transient", 1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}


def subjects(dataset):
    return WESAD_SUBJECTS if dataset == "wesad" else DALIA_SUBJECTS


def log(msg, path=None):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- raw data loading
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def subject_pickle(root, dataset, subj):
    p = os.path.join(root, subj, f"{subj}.pkl")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found. --data-root must be the folder that contains {subj}\\{subj}.pkl")
    return p


def ecg_hr_labels(ecg, fs_ecg, n_win):
    """Reference heart rate of every 8 s window (start 2k s) from the chest ECG.
    R peaks: neurokit2 (method 'neurokit'); RR outside 0.3-2.0 s removed; label = 60 / mean RR of the RR intervals
    whose closing beat lies inside the window; at least 4 valid intervals, otherwise NaN."""
    import neurokit2 as nk
    ecg = np.asarray(ecg, dtype=np.float64).reshape(-1)
    clean = nk.ecg_clean(ecg, sampling_rate=fs_ecg, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs_ecg, method="neurokit")
    r = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
    tb = r / fs_ecg
    rr = np.diff(tb)
    tc = tb[1:]
    ok = (rr >= 0.3) & (rr <= 2.0)
    rr, tc = rr[ok], tc[ok]
    hr = np.full(n_win, np.nan, np.float32)
    lo = np.searchsorted(tc, np.arange(n_win) * STEP_SEC, side="left")
    hi = np.searchsorted(tc, np.arange(n_win) * STEP_SEC + WIN_SEC, side="left")
    for k in range(n_win):
        if hi[k] - lo[k] >= 4:
            hr[k] = 60.0 / rr[lo[k]:hi[k]].mean()
    return hr, len(r)


def load_raw_subject(root, dataset, subj):
    """Returns ppg (64 Hz), acc (32 Hz, 3 axes), hr per window (NaN = invalid), activity per window, n_win."""
    d = load_pickle(subject_pickle(root, dataset, subj))
    w = d["signal"]["wrist"]
    ppg = np.asarray(w["BVP"], np.float64).reshape(-1)
    acc = np.asarray(w["ACC"], np.float64).reshape(-1, 3)
    T = min(len(ppg) / 64.0, len(acc) / 32.0)
    if dataset == "wesad":
        ecg = d["signal"]["chest"]["ECG"]
        T = min(T, len(ecg) / 700.0)
        n_win = int((T - WIN_SEC) // STEP_SEC) + 1
        hr, n_peaks = ecg_hr_labels(ecg, 700, n_win)
        lab = np.asarray(d["label"]).reshape(-1)               # 700 Hz protocol labels
        act = np.full(n_win, -1, np.int16)
        for k in range(n_win):
            seg = lab[int(k * STEP_SEC * 700): int((k * STEP_SEC + WIN_SEC) * 700)]
            seg = seg[(seg >= 0) & (seg <= 4)]
            if len(seg):
                act[k] = np.bincount(seg).argmax()
    else:
        hr_all = np.asarray(d["label"], np.float32).reshape(-1)
        n_win = min(int((T - WIN_SEC) // STEP_SEC) + 1, len(hr_all))
        hr = hr_all[:n_win].copy()
        act_raw = np.asarray(d.get("activity", np.full(int(T * 4), -1))).reshape(-1).astype(np.int64)
        act = np.full(n_win, -1, np.int16)
        for k in range(n_win):
            seg = act_raw[k * STEP_SEC * 4: (k * STEP_SEC + WIN_SEC) * 4]
            seg = seg[seg >= 0]
            if len(seg):
                act[k] = np.bincount(seg).argmax()
        n_peaks = -1
    bad = ~np.isfinite(hr) | (hr < HR_VALID[0]) | (hr > HR_VALID[1])
    hr[bad] = np.nan
    return dict(ppg=ppg, acc=acc, hr=hr, act=act, n_win=n_win, n_peaks=n_peaks)


# ----------------------------------------------------------------------------- partition and calibration arms
def geometry(t0):
    """t0: window start times of ALL windows of a subject (valid or not). Returns cal_end and test start."""
    T = float(t0[-1] + WIN_SEC)
    cal_end = RHO * T
    return T, cal_end, cal_end + GUARD


def _block(t0, s, length, valid):
    return np.where(valid & (t0 >= s) & (t0 + WIN_SEC <= s + length))[0]


def _scan(t0, y, valid, smin, smax, step=10.0, length=CALIB, min_n=100):
    out = []
    for s in np.arange(smin, smax + 1e-6, step):
        idx = _block(t0, s, length, valid)
        if len(idx) >= min_n:
            out.append((float(s), idx, float(np.mean(y[idx]))))
    return out


def calibration_arms(t0, y, valid):
    """All pre-registered arms. y may contain NaN (invalid windows are never selected).
    The oracle arm early_hrmatched uses the mean reference HR of the test region."""
    T, cal_end, test_start = geometry(t0)
    in_cal = valid & (t0 + WIN_SEC <= cal_end)
    test = valid & (t0 >= test_start)
    hr_test = float(np.mean(y[test]))
    arms = {}
    arms["contiguous_early"] = np.where(in_cal & (t0 + WIN_SEC <= CALIB))[0]
    b = np.array([k * (cal_end - BLOCK) / (K_BLOCKS - 1) for k in range(K_BLOCKS)])
    arms["distributed"] = np.unique(np.concatenate([_block(t0, s, BLOCK, in_cal) for s in b]))
    arms["contiguous_late"] = _block(t0, cal_end - CALIB, CALIB, in_cal)
    cands = _scan(t0, y, in_cal, 0.0, 0.5 * cal_end - CALIB)
    arms["early_hrmatched"] = min(cands, key=lambda c: abs(c[2] - hr_test))[1]
    med = float(np.median(y[in_cal]))
    allc = _scan(t0, y, in_cal, 0.0, cal_end - CALIB)
    arms["early_active"] = next((c[1] for c in allc if c[2] >= med), allc[-1][1])
    # hr_coverage (NOT oracle): ten non-overlapping 30 s blocks on a 30 s grid whose mean HRs are closest to the
    # 5th, 15th, ..., 95th percentiles of the calibration-region heart rate (enrollment labels only).
    grid = [(s, _block(t0, s, BLOCK, in_cal)) for s in np.arange(0.0, cal_end - BLOCK + 1e-6, BLOCK)]
    grid = [(s, i, float(np.mean(y[i]))) for s, i in grid if len(i) >= 8]
    targets = np.percentile(y[in_cal], np.arange(5, 100, 10))
    used, chosen = set(), []
    for tq in targets:
        k = min((k for k in range(len(grid)) if k not in used), key=lambda k: abs(grid[k][2] - tq))
        used.add(k); chosen.append(grid[k][1])
    arms["hr_coverage"] = np.unique(np.concatenate(chosen))
    return arms, dict(T=T, cal_end=cal_end, test_idx=np.where(test)[0], hr_test=hr_test)


def arm_properties(idx, t0, y, act, info):
    seg = 1 + int(np.sum(np.diff(t0[idx]) > STEP_SEC + 1e-6)) if len(idx) else 0
    return dict(n_windows=int(len(idx)), n_segments=seg, n_activities=int(len(set(act[idx][act[idx] >= 0]))),
                hr_mean=float(np.mean(y[idx])), hr_gap=float(np.mean(y[idx]) - info["hr_test"]),
                time_gap_min=float((info["cal_end"] + GUARD - np.mean(t0[idx] + WIN_SEC / 2)) / 60.0),
                start_s=float(t0[idx].min()))


# ----------------------------------------------------------------------------- statistics
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); run = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        run = min(run, p[i] * n / rank); q[i] = run
    return q


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
