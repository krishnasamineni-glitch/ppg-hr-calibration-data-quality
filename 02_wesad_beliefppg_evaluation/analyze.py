"""
analyze.py - step 4 of confirmation study C: the pre-registered analysis (PREREGISTRATION.md, section 5).

Reads every finished results_all.csv under <work>, applies the pre-registered tests and writes
    <work>/CONFIRM_SUMMARY.md, <work>/confirm_tests.csv, <work>/confirm_arm_means.csv, <work>/confirm_regression.csv

    python analyze.py --work C:\\PPG\\confirm
"""
import os, glob, argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
import confirm_common as CC

PRIMARY_OP = {"resnet": "AFP", "belief": "BIAS"}
CONTRASTS = [  # (arm, reference, hypothesis id)
    ("early_hrmatched", "contiguous_early", "H2"),
    ("hr_coverage", "contiguous_early", "H3"),
    ("contiguous_late", "contiguous_early", "H5"),
    ("distributed", "contiguous_early", "S1"),
    ("early_active", "contiguous_early", "S2"),
    ("early_hrmatched", "contiguous_late", "S3"),
]


def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b).pvalue)


def joint_model(cells, n_boot=2000, seed=0):
    X = np.c_[np.ones(len(cells)), cells.abs_gap, cells.tgap]
    b = np.linalg.lstsq(X, cells.mae.values, rcond=None)[0]
    rng = np.random.default_rng(seed); subs = cells.subject.unique(); bs = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs))
        cc = pd.concat([cells[cells.subject == s] for s in pick])
        Xb = np.c_[np.ones(len(cc)), cc.abs_gap, cc.tgap]
        bs.append(np.linalg.lstsq(Xb, cc.mae.values, rcond=None)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    z = cells[["mae", "abs_gap", "tgap"]].apply(lambda c: (c - c.mean()) / c.std())
    bz = np.linalg.lstsq(np.c_[np.ones(len(z)), z.abs_gap, z.tgap], z.mae.values, rcond=None)[0]
    return dict(intercept=b[0], b_hrgap=b[1], b_hrgap_lo=lo[1], b_hrgap_hi=hi[1], b_time=b[2], b_time_lo=lo[2],
                b_time_hi=hi[2], std_b_hrgap=bz[1], std_b_time=bz[2],
                rho_hrgap=spearmanr(cells.abs_gap, cells.mae).statistic, rho_time=spearmanr(cells.tgap, cells.mae).statistic)


def analyze_run(d, model, op):
    d = d[d.operator.isin([op, "BASE"])]
    m = d[d.operator == op].pivot(index="subject", columns="arm", values="mae")
    base = d[(d.operator == "BASE") & (d.arm == "contiguous_early")].set_index("subject").mae.reindex(m.index)
    tests = []
    for arm, ref, h in CONTRASTS:
        tests.append(dict(family="contrast", hyp=h, arm=arm, reference=ref, mae=m[arm].mean(), ref_mae=m[ref].mean(),
                          reduction_pct=100 * (m[ref].mean() - m[arm].mean()) / m[ref].mean(),
                          better=int((m[arm] < m[ref]).sum()), n=len(m), p=wil(m[arm], m[ref])))
    for arm in CC.ARMS:
        tests.append(dict(family="vs_BASE", hyp="H4" if arm == "hr_coverage" else "", arm=arm, reference="BASE",
                          mae=m[arm].mean(), ref_mae=base.mean(), reduction_pct=100 * (base.mean() - m[arm].mean()) / base.mean(),
                          better=int((m[arm] < base).sum()), n=len(m), p=wil(m[arm], base)))
    t = pd.DataFrame(tests)
    for f in t.family.unique():
        t.loc[t.family == f, "p_adj"] = CC.bh(t.loc[t.family == f, "p"].values)
    cells = d[d.operator == op].assign(abs_gap=lambda x: x.hr_gap.abs(), tgap=lambda x: x.time_gap_min)
    return t, cells[["subject", "arm", "mae", "abs_gap", "tgap"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
    runs = sorted(glob.glob(os.path.join(a.work, "*", "*_seed*", "results_all.csv")))
    if not runs:
        raise SystemExit("no finished run found (results_all.csv)")
    all_t, all_r, all_means, md = [], [], [], ["# Confirmation study C: pre-registered results", ""]
    groups = {}
    for f in runs:
        ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model, seed = os.path.basename(os.path.dirname(f)).split("_seed")
        d = pd.read_csv(f)
        op = PRIMARY_OP[model]
        means = d.groupby(["arm", "operator"]).agg(mae=("mae", "mean"), bias=("bias", "mean"), hr_gap=("hr_gap", "mean"),
                                                   time_gap_min=("time_gap_min", "mean"), n_windows=("n_windows", "mean")).reset_index()
        all_means.append(means.assign(dataset=ds, model=model, seed=seed))
        t, cells = analyze_run(d, model, op)
        all_t.append(t.assign(dataset=ds, model=model, seed=seed, operator=op))
        jm = joint_model(cells); all_r.append(dict(dataset=ds, model=model, seed=seed, operator=op, kind="per seed", **jm))
        groups.setdefault((ds, model), []).append(cells.assign(seed=seed))
        md += [f"## {ds}, {model}, seed {seed}, primary operator {op}", "",
               f"BASE {d[(d.operator == 'BASE') & (d.arm == 'contiguous_early')].mae.mean():.2f} bpm; "
               + "; ".join(f"{r.arm} {r.mae:.2f}" for r in means[means.operator == op].itertuples()), "",
               "```\n" + t.round(4).to_string(index=False) + "\n```", "",
               f"H1 joint model: {jm['b_hrgap']:.3f} bpm per bpm of |HR gap| [{jm['b_hrgap_lo']:.3f}, {jm['b_hrgap_hi']:.3f}], "
               f"{jm['b_time']:.3f} bpm per min of time gap [{jm['b_time_lo']:.3f}, {jm['b_time_hi']:.3f}]", ""]
    for (ds, model), cl in groups.items():   # seed-mean cells (residual network, three seeds)
        if len(cl) > 1:
            c = pd.concat(cl).groupby(["subject", "arm"]).mean(numeric_only=True).reset_index()
            jm = joint_model(c); all_r.append(dict(dataset=ds, model=model, seed="mean", operator=PRIMARY_OP[model], kind="seed mean", **jm))
            md += [f"## {ds}, {model}, seed-mean joint model", "",
                   f"H1: {jm['b_hrgap']:.3f} [{jm['b_hrgap_lo']:.3f}, {jm['b_hrgap_hi']:.3f}] per bpm; time {jm['b_time']:.3f} "
                   f"[{jm['b_time_lo']:.3f}, {jm['b_time_hi']:.3f}] per min", ""]
    T = pd.concat(all_t); R = pd.DataFrame(all_r); M = pd.concat(all_means)
    T.to_csv(os.path.join(a.work, "confirm_tests.csv"), index=False)
    R.to_csv(os.path.join(a.work, "confirm_regression.csv"), index=False)
    M.to_csv(os.path.join(a.work, "confirm_arm_means.csv"), index=False)
    md += ["## Pre-registered decisions", ""]
    for (ds, model) in groups:
        rr = R[(R.dataset == ds) & (R.model == model)]
        key = rr[rr.kind == "seed mean"] if (rr.kind == "seed mean").any() else rr[rr.seed == "42"]
        h1 = bool((key.b_hrgap_lo > 0).all())
        tt = T[(T.dataset == ds) & (T.model == model)]
        def dec(h):
            x = tt[tt.hyp == h]
            ok = (x.p_adj < 0.05) & (x.mae < x.ref_mae)
            return f"{int(ok.sum())} of {len(x)} seeds"
        md += [f"- {ds} / {model}: H1 {'CONFIRMED' if h1 else 'NOT confirmed'}; H2 {dec('H2')}; H3 {dec('H3')}; "
               f"H4 {dec('H4')}; H5 {dec('H5')}"]
    with open(os.path.join(a.work, "CONFIRM_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md[-len(groups) - 2:]))


if __name__ == "__main__":
    main()
