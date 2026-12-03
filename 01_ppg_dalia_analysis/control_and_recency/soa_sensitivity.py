"""
soa_sensitivity.py   (answers: Reviewer 3 section 4.3)
=====================================================
Sensitivity of the label-free statistics-only adaptation (SOA) to its shrinkage constants N_mu (BN means) and
N_sigma (BN variances). The study used N_mu = 30 and N_sigma = 150. Uses the saved base models.

    python soa_sensitivity.py --results <WORK_ROOT>\\seed42
Output (in <results>\\revision\\soa): soa_S*.csv, soa_all.csv, soa_grid.csv (mean MAE by protocol and constants)
About 1 min per subject on CPU.
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S

N_MU = [0, 10, 30, 100, 300]
N_SIGMA = [0, 50, 150, 500, 1500]


def run_subject(subj, outdir):
    import tensorflow as tf
    from ppgp import data as D
    from ppgp import model as M
    from ppgp import personalize as P
    out = os.path.join(outdir, f"soa_{subj}.csv")
    if os.path.exists(out):
        print(f"[skip] {subj}"); return
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{subj}")
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    t1, total, cal_end, test = S.geometry(t0)
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    base_mae = float(np.mean(np.abs(base.predict(X[test], batch_size=256, verbose=0).reshape(-1) - y[test])))
    sets = {"contiguous": S.contiguous_early(t0), "distributed": S.distributed_paper(t0)}
    rows = [dict(subject=subj, protocol="none", n_mu=-1, n_sigma=-1, mae=base_mae)]
    for proto, cal in sets.items():
        for nm in N_MU:
            for ns in N_SIGMA:
                C.SOA_PRIOR_WINDOWS, C.SOA_PRIOR_WINDOWS_VAR = nm, ns
                m = M.clone(base)
                P.soa(m, X[cal])
                mae = float(np.mean(np.abs(m.predict(X[test], batch_size=256, verbose=0).reshape(-1) - y[test])))
                rows.append(dict(subject=subj, protocol=proto, n_mu=nm, n_sigma=ns, mae=mae))
                del m
        print(f"  {subj} {proto}: done", flush=True)
        tf.keras.backend.clear_session()
        base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    C.SOA_PRIOR_WINDOWS, C.SOA_PRIOR_WINDOWS_VAR = 30, 150
    pd.DataFrame(rows).to_csv(out, index=False)


def summarize(outdir):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir) if f.startswith("soa_S")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "soa_all.csv"), index=False)
    base = d[d.protocol == "none"].mae.mean()
    g = d[d.protocol != "none"].groupby(["protocol", "n_mu", "n_sigma"]).mae.mean().reset_index()
    g.to_csv(os.path.join(outdir, "soa_grid.csv"), index=False)
    lines = [f"BASE mean MAE {base:.3f} bpm"]
    for proto in ("contiguous", "distributed"):
        p = g[g.protocol == proto].pivot(index="n_mu", columns="n_sigma", values="mae")
        lines += [f"\n{proto}: rows N_mu, columns N_sigma", p.round(3).to_string(),
                  f"best {p.min().min():.3f}  worst {p.max().max():.3f}  study setting (30,150): {p.loc[30,150]:.3f}"]
    open(os.path.join(outdir, "soa_summary.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True)
    ap.add_argument("--subjects", nargs="+", default=None); ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results)
    outdir = os.path.join(C.OUTPUT_ROOT, "revision", "soa"); os.makedirs(outdir, exist_ok=True)
    if not a.summary_only:
        for s in (a.subjects or C.SUBJECTS):
            run_subject(s, outdir)
    summarize(outdir)


if __name__ == "__main__":
    main()
