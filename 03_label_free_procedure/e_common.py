"""
e_common.py - PRE-REGISTERED definitions of Study E (label-shift-aware personalization).

Study E reuses the partition, caches and trained fold models of Study C (confirm_common.py, run_resnet.py and
run_beliefppg.py are verbatim copies of the frozen Study C files). Everything new is defined here and in
PREREGISTRATION_E.md. Do not edit after the freeze; any change goes into DEVIATIONS_E.md.

Partition of every recording (all times in seconds):
    calibration region  windows ending before cal_end = half the recording (labelled, as in Study C)
    usage proxy U       windows starting in [test_start, test_start + 600)   -> PPG only, labels never read
    scoring region Z    valid windows starting at or after test_start + 600 + 8 (one-window guard)
"""
import numpy as np
import confirm_common as CC

USAGE_SEC = 600.0            # unlabelled usage proxy: the first 10 min after the calibration region
GAP_GATE_BPM = 5.0           # do-no-harm gate: personalize only if |estimated gap| <= 5 bpm
KDE_BW = 3.0                 # bpm, density-ratio weights of the reweighted arm
W_CLIP = 10.0                # weights clipped at 10 x their mean before normalization
ESS_MIN = 30.0               # reweighted arm falls back to BASE when the effective sample size is below 30 windows
NI_MARGIN = 0.5              # bpm, non-inferiority margin against BASE
INNER_VAL = 0.2              # validation gate: last 20 % of the selected windows in time
QUANTILES = np.arange(5, 100, 10)

ARMS_FIT = ["early", "late", "oracle_matched", "pred_matched", "early_rw"]          # arms that need a fine-tuning
ARMS_ALL = ["BASE"] + ARMS_FIT + ["early_gapgate", "P_pm_gapgate", "early_valgate", "pm_valgate"]


def regions(t0, valid, has_pred):
    """Masks over all windows: in_cal (valid, labelled calibration windows with a model input), U, Z."""
    T, cal_end, test_start = CC.geometry(t0)
    in_cal = valid & has_pred & (t0 + CC.WIN_SEC <= cal_end)
    U = has_pred & (t0 >= test_start) & (t0 + CC.WIN_SEC <= test_start + USAGE_SEC)
    Z = valid & has_pred & (t0 >= test_start + USAGE_SEC + CC.GUARD)
    return dict(T=T, cal_end=cal_end, test_start=test_start, in_cal=in_cal, U=U, Z=Z)


def grid_blocks(t0, in_cal, cal_end):
    """Non-overlapping 30 s blocks on a 30 s grid inside the calibration region with at least 8 usable windows."""
    out = []
    for s in np.arange(0.0, cal_end - CC.BLOCK + 1e-6, CC.BLOCK):
        i = np.where(in_cal & (t0 >= s) & (t0 + CC.WIN_SEC <= s + CC.BLOCK))[0]
        if len(i) >= 8:
            out.append(i)
    return out


def quantile_match(blocks, values, targets):
    """Greedy: for each target in turn, the unused block whose value is closest (the hr_coverage rule of Study C)."""
    used, chosen = set(), []
    for tq in targets:
        k = min((k for k in range(len(blocks)) if k not in used), key=lambda k: abs(values[k] - tq))
        used.add(k); chosen.append(blocks[k])
    return np.unique(np.concatenate(chosen))


def selections(t0, y, pred, R):
    """Index sets of the selection arms. y: reference HR (NaN invalid), pred: base-model HR (NaN without input).
    Only pred is read inside U; y is read in Z only by the oracle arm."""
    in_cal = R["in_cal"]
    S = {}
    S["early"] = np.where(in_cal & (t0 + CC.WIN_SEC <= CC.CALIB))[0]
    S["late"] = np.where(in_cal & (t0 >= R["cal_end"] - CC.CALIB))[0]
    blocks = grid_blocks(t0, in_cal, R["cal_end"])
    pU = pred[R["U"]]
    S["pred_matched"] = quantile_match(blocks, [float(np.mean(pred[b])) for b in blocks], np.percentile(pU, QUANTILES))
    S["oracle_matched"] = quantile_match(blocks, [float(np.mean(y[b])) for b in blocks],
                                         np.percentile(y[R["Z"]], QUANTILES))
    return S


def gaps(idx, t0, y, pred, R):
    """True gap (calibration labels vs scoring-region labels), estimated label-free gap (base predictions on the
    selected windows vs base predictions on U) and time gap to the scoring region in minutes."""
    return dict(true_gap=float(np.mean(y[idx]) - np.mean(y[R["Z"]])),
                est_gap=float(np.mean(pred[idx]) - np.mean(pred[R["U"]])),
                time_gap_min=float((R["test_start"] + USAGE_SEC + CC.GUARD - np.mean(t0[idx] + CC.WIN_SEC / 2)) / 60.0),
                n_windows=int(len(idx)), hr_cal=float(np.mean(y[idx])))


def _kde(x, at, bw=KDE_BW):
    d = (at[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * d * d).mean(1) / (bw * np.sqrt(2 * np.pi))


def density_ratio_weights(p_cal, p_U):
    """Label-shift weights w_i = q_U(p_i) / q_cal(p_i) on the base-model predicted HR (Gaussian KDE, bw 3 bpm),
    clipped at 10 x the mean and normalized to mean 1. Returns weights and the effective sample size."""
    w = _kde(p_U, p_cal) / np.maximum(_kde(p_cal, p_cal), 1e-12)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones_like(p_cal), 0.0
    w = np.minimum(w, W_CLIP * w.mean())
    w = w / w.mean()
    ess = float(w.sum() ** 2 / np.sum(w * w))
    return w.astype(np.float32), ess


def inner_split(t0_sel):
    """Positions (into the selection) of inner-training and inner-validation windows: validation = last 20 % in
    time; training windows overlapping a validation window (|dt| < 8 s) are purged."""
    o = np.argsort(t0_sel)
    nv = int(np.ceil(INNER_VAL * len(o)))
    va = o[-nv:]
    tv = t0_sel[va]
    tr = np.array([i for i in o[:-nv] if np.all(np.abs(t0_sel[i] - tv) >= CC.WIN_SEC)], int)
    return tr, va
