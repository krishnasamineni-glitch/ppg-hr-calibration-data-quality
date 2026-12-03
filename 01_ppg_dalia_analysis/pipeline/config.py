"""
config.py - every setting of the study in one place.
"""
# ---------------------------------------------------------------------------
# Python 3.12 + tf_keras (Keras 2) compatibility shim.
#
# tf_keras seeds an unseeded RandomGenerator with `random.randint(1, 1e9)`.
# The upper bound is a float, which Python < 3.12 tolerated but 3.12 rejects:
#     TypeError: 'float' object cannot be interpreted as an integer
# It fires inside both `load_model` and `clone_model` for any model that
# contains an unseeded Dropout, which makes the saved base models unloadable.
# Coercing the bounds to int restores the pre-3.12 behaviour and changes
# nothing else: the values drawn are identical.
# ---------------------------------------------------------------------------
import random as _random

if not getattr(_random, "_ppgp_randint_patched", False):
    # Patch the CLASS method, not just the module-level function: tf_keras
    # draws its seed from a private `random.Random()` instance, which a
    # module-level patch does not reach.  `random.randint` at module level is
    # a bound method captured at import time, so it is rebound as well.
    _ppgp_cls_randint = _random.Random.randint

    def _ppgp_randint(self, a, b):
        return _ppgp_cls_randint(self, int(a), int(b))

    _random.Random.randint = _ppgp_randint
    _random.randint = _random._inst.randint
    _random._ppgp_randint_patched = True

import os

# ---------------------------------------------------------------------------
# 1. WHERE IS THE DATASET?  (folder that CONTAINS S1, S2, ..., S15)
# ---------------------------------------------------------------------------
# The program checks these folders one by one and uses the first one that
# exists.  You can also set an environment variable PPG_DALIA_ROOT instead.
CANDIDATE_DATA_ROOTS = [
    os.environ.get("PPG_DALIA_ROOT", ""),
    r"D:\peddakrishna sir\DATASET\PPG_FieldStudy",
    r"D:\Veeraswamy\Paper-1\peddakrishna sir\DATASET\PPG_FieldStudy",
    r"E:\Veeraswamy\PPG_FieldStudy",
    r"D:\Veeraswamy\PPG_FieldStudy",
    r"C:\PPG\PPG_FieldStudy",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "PPG_FieldStudy"),
    "PPG_FieldStudy",
]


def find_data_root():
    for c in CANDIDATE_DATA_ROOTS:
        if c and os.path.isfile(os.path.join(c, "S1", "S1.pkl")):
            return c
    return None


# ---------------------------------------------------------------------------
# 2. WHERE TO WRITE RESULTS
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.join(PROJECT_DIR, "results")

# ---------------------------------------------------------------------------
# 3. SIGNAL SETTINGS  (PPG-DaLiA conventions)
# ---------------------------------------------------------------------------
FS = 64                 # common sampling rate (Hz) = wrist PPG rate
FS_PPG = 64
FS_ACC = 32
FS_ACTIVITY = 4         # activity label rate in the dataset
WIN_SEC = 8             # window length in seconds (dataset convention)
STEP_SEC = 2            # hop between windows (dataset convention, 1 label / 2 s)
WIN_LEN = WIN_SEC * FS  # 512 samples
STEP_LEN = STEP_SEC * FS
N_CH = 4                # PPG, ACC-x, ACC-y, ACC-z
PPG_BAND = (0.5, 8.0)   # band-pass for PPG (Hz)
SUBJECTS = [f"S{i}" for i in range(1, 16)]

ACTIVITY_NAMES = {
    0: "transient", 1: "sitting", 2: "stairs", 3: "table soccer", 4: "cycling",
    5: "driving", 6: "lunch", 7: "walking", 8: "working",
}

# ---------------------------------------------------------------------------
# 4. PERSONALIZATION PROTOCOL
# ---------------------------------------------------------------------------
# Calibration data is drawn from the first CAL_FRACTION of the held-out
# subject's recording (chrono = one contiguous block at the start; spread =
# 30 s blocks distributed over that region).  Test data = every window that
# starts at least GUARD_SEC after the end of the calibration region, so the
# test set is identical for every protocol and every budget C.
CALIB_SECONDS = [30, 60, 120, 180, 300]

# PRIMARY ENDPOINT.  Every headline table (T1, T3, T5, T6, T7, T8a, T8b) and
# every figure that fixes a single budget uses this value.  The manuscript and
# CHANGELOG_v2.md declare C = 300 s as the primary endpoint, so this must be
# 300.  The full budget sweep C in CALIB_SECONDS is still reported in T2/F1.
DEFAULT_CALIB_SEC = 300

# Only used by the legacy v1 split (LEGACY_SPLIT_V1 = True); kept so the old
# behaviour can still be reproduced for comparison.
TEST_START_SEC = 300

# Personalization methods evaluated (see ppgp/personalize.py)
METHODS = ["BASE", "OFFSET", "SOA", "AFP", "SOA_AFP", "HEAD", "FULL"]

# ---------------------------------------------------------------------------
# 5. MODEL / TRAINING SETTINGS
# ---------------------------------------------------------------------------
MODEL_CFG = dict(widths=(32, 64, 96, 128), kernel=5, stem_kernel=7, dropout=0.10, head_units=64)

# Three run sizes. "smoke" = synthetic data, only checks that the code works.
RUN_MODES = {
    "smoke": dict(n_folds=2, epochs=1, batch=32, patience=1,
                  calib_seconds=[30, 120], pers_epochs=3, do_int8=True, synthetic=True),
    "quick": dict(n_folds=3, epochs=6, batch=64, patience=3,
                  calib_seconds=[60, 120], pers_epochs=30, do_int8=True, synthetic=False),
    "full":  dict(n_folds=15, epochs=60, batch=64, patience=8,
                  calib_seconds=CALIB_SECONDS, pers_epochs=50, do_int8=True, synthetic=False),
}

PERS_LR = {"AFP": 1e-3, "SOA_AFP": 1e-3, "HEAD": 1e-3, "FULL": 1e-4}
# SOA shrinkage: subject statistics get weight n/(n+N0), n = calibration windows.
# The variance is adapted more conservatively than the mean because a short
# calibration segment (often one activity) under-estimates the deployment variance.
# ---------------------------------------------------------------------------
# v2 experimental-design corrections (see CHANGELOG_v2.md)
# ---------------------------------------------------------------------------
# The calibration region is the first CAL_FRACTION of each recording; the test
# region is everything after it (plus a guard).  Both protocols and EVERY
# calibration budget therefore share ONE identical test set, and no calibration
# window ever occurs after a test window (the experiment is causal).
CAL_FRACTION = 0.5
# Order in which the spread-protocol candidate blocks are consumed.  Chosen by
# greedy farthest-point search so that every prefix is both maximally spread and
# a strict SUBSET of every longer prefix: calibration budgets are nested.
SPREAD_BLOCK_ORDER = [0, 9, 4, 2, 6, 1, 3, 5, 7, 8]
BLOCK_SEC = 30
# INT8 representative data: population only.  Setting this True reproduces the
# v1 behaviour, in which the held-out subject's calibration inputs also set the
# activation ranges.
INT8_REP_INCLUDE_CALIB = False
# Reference heart rates outside this range, or non-finite, are discarded.
HR_VALID_BPM = (30.0, 240.0)
# Set True to restore the v1 (confounded, acausal, non-nested) split logic.
LEGACY_SPLIT_V1 = False

# Statistical reporting (declared in advance, not chosen after seeing results).
N_BOOTSTRAP = 1000                 # subject-cluster bootstrap resamples for agreement CIs
TOST_MARGIN_BPM = 0.25             # prespecified equivalence margin
TOST_PAIRS = [("AFP", "FULL"), ("AFP", "SOA_AFP"), ("AFP", "HEAD")]

SOA_PRIOR_WINDOWS = 30        # prior strength for the BN means
SOA_PRIOR_WINDOWS_VAR = 150   # prior strength for the BN variances
SEED = 42
