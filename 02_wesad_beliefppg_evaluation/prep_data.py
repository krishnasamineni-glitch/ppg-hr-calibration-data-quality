"""
prep_data.py - step 1 of confirmation study C.

Reads the original dataset pickles once and writes one cache file per subject:
    <work>/<dataset>/cache/<S>.npz :  ppg (64 Hz), acc (32 Hz), hr per window (NaN = invalid), act, t0, X (windows for the
                                      residual network: PPG band-pass 0.5-8 Hz zero phase, ACC resampled to 64 Hz)
For WESAD the reference heart rate is derived from the chest ECG (confirm_common.ecg_hr_labels).

    python prep_data.py --dataset wesad --data-root C:\\PPG\\data\\WESAD --work C:\\PPG\\confirm
    python prep_data.py --dataset dalia --data-root C:\\PPG\\PPG_FieldStudy --work C:\\PPG\\confirm
"""
import os, argparse
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly
import confirm_common as CC


def windows_for_resnet(ppg, acc, n_win):
    b, a = butter(4, [0.5 / 32.0, 8.0 / 32.0], btype="band")
    p = filtfilt(b, a, ppg).astype(np.float32)
    ac = resample_poly(acc, 2, 1, axis=0).astype(np.float32)
    T = min(len(p), len(ac))
    Xc = np.concatenate([p[:T, None], ac[:T]], axis=1)
    n = min(n_win, 1 + (T - CC.WIN_LEN) // CC.STEP_LEN)
    X = np.stack([Xc[i * CC.STEP_LEN: i * CC.STEP_LEN + CC.WIN_LEN] for i in range(n)]).astype(np.float32)
    return X, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["wesad", "dalia"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--subjects", nargs="*", default=None)
    a = ap.parse_args()
    out = os.path.join(a.work, a.dataset, "cache"); os.makedirs(out, exist_ok=True)
    logp = os.path.join(a.work, a.dataset, "prep_log.txt")
    rows = []
    for s in (a.subjects or CC.subjects(a.dataset)):
        fp = os.path.join(out, f"{s}.npz")
        if os.path.exists(fp):
            CC.log(f"{s}: cached", logp); continue
        r = CC.load_raw_subject(a.data_root, a.dataset, s)
        X, n = windows_for_resnet(r["ppg"], r["acc"], r["n_win"])
        hr, act = r["hr"][:n], r["act"][:n]
        t0 = (np.arange(n) * CC.STEP_SEC).astype(np.float32)
        np.savez_compressed(fp, X=X, hr=hr, act=act, t0=t0, ppg=r["ppg"].astype(np.float32),
                            acc=r["acc"].astype(np.float32), n_win=n)
        v = np.isfinite(hr)
        CC.log(f"{s}: {n} windows, {int((~v).sum())} invalid reference, HR {np.nanmin(hr):.1f}-{np.nanmax(hr):.1f} bpm, "
               f"mean {np.nanmean(hr):.1f}, duration {(t0[-1] + CC.WIN_SEC) / 60:.1f} min, R-peaks {r['n_peaks']}", logp)
        rows.append((s, n, int((~v).sum()), float(np.nanmean(hr))))
    CC.log(f"prep done: {a.dataset}, {len(rows)} new subjects", logp)


if __name__ == "__main__":
    main()
