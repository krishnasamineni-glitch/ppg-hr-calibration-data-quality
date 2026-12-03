"""
ppgp/data.py
============
Loads PPG-DaLiA, filters, resamples, windows and caches every subject as one
.npz file so that the later stages are fast.

Output per subject (results/processed/Sx.npz):
    X      : (N, 512, 4) float32   [PPG, ACCx, ACCy, ACCz]  (NOT normalised)
    y      : (N,)        float32   heart rate in BPM (ECG reference)
    act    : (N,)        int16     activity id of the window (-1 if unknown)
    t0     : (N,)        float32   start time of the window in seconds
"""
import os
import pickle
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

import config as C


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def bandpass(x, low, high, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x, axis=0).astype(np.float32)


def load_subject_pickle(subject, data_root):
    path = os.path.join(data_root, subject, f"{subject}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")   # pickles were written by Python 2


def subject_to_windows(data):
    """Turn one raw subject dictionary into (X, y, act, t0)."""
    sig = data["signal"]["wrist"]
    ppg = np.asarray(sig["BVP"], dtype=np.float32).reshape(-1)          # 64 Hz
    acc = np.asarray(sig["ACC"], dtype=np.float32).reshape(-1, 3)       # 32 Hz
    hr = np.asarray(data["label"], dtype=np.float32).reshape(-1)        # 1 per 2 s

    ppg = bandpass(ppg, C.PPG_BAND[0], C.PPG_BAND[1], C.FS_PPG)
    acc = resample_poly(acc, C.FS // C.FS_ACC, 1, axis=0).astype(np.float32)  # 32 -> 64 Hz

    T = min(len(ppg), len(acc))
    X_cont = np.concatenate([ppg[:T, None], acc[:T]], axis=1)             # (T, 4)

    # activity (4 Hz) -> one id per window (majority vote inside the window)
    act_raw = None
    if "activity" in data:
        act_raw = np.asarray(data["activity"]).reshape(-1).astype(np.int64)

    n_win = 1 + (T - C.WIN_LEN) // C.STEP_LEN
    n_win = min(n_win, len(hr))
    X = np.empty((n_win, C.WIN_LEN, C.N_CH), np.float32)
    act = np.full(n_win, -1, np.int16)
    t0 = np.empty(n_win, np.float32)
    for i in range(n_win):
        s = i * C.STEP_LEN
        X[i] = X_cont[s:s + C.WIN_LEN]
        t0[i] = s / C.FS
        if act_raw is not None:
            a0 = i * C.STEP_SEC * C.FS_ACTIVITY
            a1 = a0 + C.WIN_SEC * C.FS_ACTIVITY
            seg = act_raw[a0:a1]
            if len(seg):
                act[i] = np.bincount(seg[seg >= 0]).argmax() if np.any(seg >= 0) else -1
    y = hr[:n_win].astype(np.float32)

    # Discard windows whose reference heart rate is missing or non-physiological.
    # (v1 did not do this; the manuscript claimed it did.  See CHANGELOG_v2.md.)
    lo, hi = C.HR_VALID_BPM
    keep = np.isfinite(y) & (y >= lo) & (y <= hi)
    n_removed = int((~keep).sum())
    if n_removed:
        X, y, act, t0 = X[keep], y[keep], act[keep], t0[keep]
    subject_to_windows.last_n_removed = n_removed
    return X, y, act, t0


# ---------------------------------------------------------------------------
# synthetic data (only for the smoke test - lets the code run without the dataset)
# ---------------------------------------------------------------------------
def synthetic_subject(seed, n_win=420):
    rng = np.random.default_rng(seed)
    T = (n_win - 1) * C.STEP_LEN + C.WIN_LEN
    t = np.arange(T) / C.FS
    # slowly drifting heart rate between 55 and 150 bpm, subject specific offset
    hr_t = 95 + 30 * np.sin(2 * np.pi * t / 600 + seed) + 10 * np.sin(2 * np.pi * t / 97) + 5 * (seed % 5)
    phase = np.cumsum(hr_t / 60.0 / C.FS) * 2 * np.pi
    amp = 1.0 + 0.3 * (seed % 3)
    ppg = amp * (np.sin(phase) + 0.35 * np.sin(2 * phase + 0.7)) + 0.4 * rng.standard_normal(T)
    motion = rng.standard_normal((T, 3)) * 0.3
    bursts = (np.sin(2 * np.pi * t / 300) > 0.6).astype(np.float32)[:, None]
    acc = motion + bursts * 2.5 * np.sin(2 * np.pi * 1.8 * t)[:, None]
    ppg = ppg + bursts[:, 0] * 1.5 * np.sin(2 * np.pi * 1.8 * t)   # motion artefact
    X_cont = np.concatenate([ppg[:, None], acc], axis=1).astype(np.float32)
    X = np.empty((n_win, C.WIN_LEN, C.N_CH), np.float32)
    y = np.empty(n_win, np.float32)
    act = np.empty(n_win, np.int16)
    t0 = np.empty(n_win, np.float32)
    for i in range(n_win):
        s = i * C.STEP_LEN
        X[i] = X_cont[s:s + C.WIN_LEN]
        y[i] = hr_t[s:s + C.WIN_LEN].mean()
        t0[i] = s / C.FS
        act[i] = 1 if bursts[s, 0] == 0 else 7
    return X, y, act, t0


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def processed_dir():
    d = os.path.join(C.OUTPUT_ROOT, "processed")
    os.makedirs(d, exist_ok=True)
    return d


def prepare_all(synthetic=False, data_root=None, verbose=True):
    """Create results/processed/Sx.npz for every subject (skips existing files)."""
    out = processed_dir()
    if not synthetic:
        data_root = data_root or C.find_data_root()
        if data_root is None:
            raise FileNotFoundError(
                "PPG-DaLiA not found. Put the PPG_FieldStudy folder (containing S1..S15) in one of the\n"
                "paths listed in config.CANDIDATE_DATA_ROOTS or set the environment variable PPG_DALIA_ROOT.")
    for si, subj in enumerate(C.SUBJECTS):
        fp = os.path.join(out, f"{subj}.npz")
        if os.path.exists(fp):
            if verbose:
                print(f"  {subj}: cached")
            continue
        if synthetic:
            X, y, act, t0 = synthetic_subject(si + 1)
        else:
            X, y, act, t0 = subject_to_windows(load_subject_pickle(subj, data_root))
        np.savez_compressed(fp, X=X, y=y, act=act, t0=t0)
        if verbose:
            nrem = getattr(subject_to_windows, "last_n_removed", 0)
            acts = sorted(set(int(a) for a in act if a >= 0))
            print(f"  {subj}: {len(y)} windows, HR {y.min():.0f}-{y.max():.0f} bpm, "
                  f"duration {t0[-1] + C.WIN_SEC:.0f} s, "
                  f"{nrem} window(s) removed by the HR validity filter, "
                  f"activity ids present: {acts}")
    return out


def load_subject_windows(subj):
    d = np.load(os.path.join(processed_dir(), f"{subj}.npz"))
    return d["X"], d["y"], d["act"], d["t0"]


def channel_stats(subjects):
    """Mean/std per channel over all windows of the given TRAINING subjects."""
    s = np.zeros(C.N_CH, np.float64)
    ss = np.zeros(C.N_CH, np.float64)
    n = 0
    for subj in subjects:
        X, _, _, _ = load_subject_windows(subj)
        flat = X.reshape(-1, C.N_CH).astype(np.float64)
        s += flat.sum(0)
        ss += (flat ** 2).sum(0)
        n += len(flat)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def normalise(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


def stack_subjects(subjects, mean, std):
    Xs, ys = [], []
    for subj in subjects:
        X, y, _, _ = load_subject_windows(subj)
        Xs.append(normalise(X, mean, std))
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)
