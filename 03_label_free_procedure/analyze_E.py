"""
analyze_E.py - pre-registered analysis of Study E (PREREGISTRATION_E.md, section 5). Writes E_SUMMARY.md and CSVs.

    python analyze_E.py --work C:\\PPG\\confirm
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy import stats
import confirm_common as CC
import e_common as E

SETTINGS = [("resnet", "dalia", [42, 1, 123]), ("resnet", "wesad", [42, 1, 123]),
            ("belief", "dalia", [42]), ("belief", "wesad", [42])]
B_BOOT, BOOT_SEED = 2000, 0
GAP_ARMS = ["early", "late", "pred_matched", "oracle_matched"]
# family of paired comparisons (two-sided Wilcoxon, Benjamini-Hochberg within each setting)
FAMILY = [("E-H2", "P_pm_gapgate", "early"), ("S1", "pred_matched", "early"), ("S2", "early_rw", "early"),
          ("S3", "P_pm_gapgate", "late"), ("S4", "oracle_matched", "early")]
NI = [("E-H3", "P_pm_gapgate"), ("E-H4", "early_gapgate"), ("S5", "pm_valgate"), ("S6", "early_valgate"),
      ("S7", "pred_matched"), ("S8", "early")]


def load(work, model, ds, seeds):
    out = []
    for sd in seeds:
        p = os.path.join(work, "studyE", f"{model}_{ds}_seed{sd}", "results_all.csv")
        if os.path.exists(p):
            out.append(pd.read_csv(p).assign(seed=sd))
    return out


def cell_means(dfs):
    """Seed-mean per subject x arm (the decisive unit for the residual network; one seed for BeliefPPG)."""
    d = pd.concat(dfs)
    return d.groupby(["subject", "arm"], as_index=False)[["mae", "true_gap", "est_gap", "time_gap_min"]].mean(), d


def wide(c):
    return c.pivot(index="subject", columns="arm", values="mae")


def boot_ci(values_fn, subs, rng):
    v = []
    for _ in range(B_BOOT):
        v.append(values_fn(rng.choice(subs, len(subs), replace=True)))
    return np.percentile(v, [2.5, 97.5])


def analyse(model, ds, seeds, dfs):
    c, raw = cell_means(dfs)
    W = wide(c)
    subs = np.array(W.index)
    rng = np.random.default_rng(BOOT_SEED)
    res = {"setting": f"{model} / {ds}", "seeds": ",".join(str(int(s)) for s in sorted(raw.seed.unique()))}
    # E-H1: label-free gap estimate against the true gap
    g = c[c.arm.isin(GAP_ARMS)].dropna(subset=["true_gap", "est_gap"])
    r = float(np.corrcoef(g.true_gap, g.est_gap)[0, 1])

    def rfun(ss):
        gg = pd.concat([g[g.subject == s] for s in ss]); return np.corrcoef(gg.true_gap, gg.est_gap)[0, 1]
    lo, hi = boot_ci(rfun, subs, rng)
    res.update(H1_r=r, H1_lo=lo, H1_hi=hi, H1_mae_est=float(np.mean(np.abs(g.est_gap - g.true_gap))),
               H1=bool(lo > 0.5))
    # paired comparisons
    rows = []
    for name, a, ref in FAMILY:
        x, y = W[a], W[ref]
        p = 1.0 if np.allclose(x, y) else float(stats.wilcoxon(x, y).pvalue)
        rows.append(dict(test=name, arm=a, reference=ref, mae=x.mean(), ref_mae=y.mean(),
                         reduction_pct=100 * (y.mean() - x.mean()) / y.mean(), better=int((x < y).sum()), n=len(x), p=p))
    T = pd.DataFrame(rows); T["p_adj"] = CC.bh(T.p)
    T["supported"] = (T.p_adj < 0.05) & (T.mae < T.ref_mae)
    # non-inferiority against BASE: upper 95 % bootstrap limit of mean(MAE_arm - MAE_BASE) < 0.5 bpm
    nrows = []
    for name, a in NI:
        d = (W[a] - W["BASE"])
        lo2, hi2 = boot_ci(lambda ss: d.loc[ss].mean(), subs, rng)
        p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(W[a], W["BASE"]).pvalue)
        nrows.append(dict(test=name, arm=a, mae=W[a].mean(), base_mae=W["BASE"].mean(), diff=d.mean(), ci_lo=lo2,
                          ci_hi=hi2, worse_than_base=int((d > 0).sum()), p_vs_base=p, noninferior=bool(hi2 < E.NI_MARGIN),
                          superior=bool(hi2 < 0)))
    N = pd.DataFrame(nrows)
    # descriptive: recovery of the early-to-oracle gain, gate activity
    gain = W["early"].mean() - W["oracle_matched"].mean()
    res["recovery_pct"] = 100 * (W["early"].mean() - W["P_pm_gapgate"].mean()) / gain if abs(gain) > 1e-9 else np.nan
    gf = raw[raw.arm.isin(["early_gapgate", "P_pm_gapgate", "early_valgate", "pm_valgate", "early_rw"])]
    res["gate_rates"] = gf.groupby("arm").gate_fired.apply(lambda v: float(np.mean(v.astype(str) == "True"))).to_dict()
    res["H2"] = bool(T.set_index("test").loc["E-H2", "supported"])
    res["H3"] = bool(N.set_index("test").loc["E-H3", "noninferior"])
    res["H4"] = bool(N.set_index("test").loc["E-H4", "noninferior"])
    means = W.mean().reindex(E.ARMS_ALL)
    per_seed = raw.groupby(["seed", "arm"]).mae.mean().unstack().reindex(columns=E.ARMS_ALL)
    return res, T.assign(setting=res["setting"]), N.assign(setting=res["setting"]), means, per_seed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
    out = []; Ts, Ns = [], []
    L = ["# Study E: label-shift-aware personalization, pre-registered results", ""]
    for model, ds, seeds in SETTINGS:
        dfs = load(a.work, model, ds, seeds)
        if not dfs:
            L += [f"## {model} / {ds}: not run yet", ""]; continue
        res, T, N, means, per_seed = analyse(model, ds, seeds, dfs)
        out.append(res); Ts.append(T); Ns.append(N)
        partial = "" if len(dfs) == len(seeds) else f" (PARTIAL: {len(dfs)} of {len(seeds)} seeds)"
        L += [f"## {model} / {ds}, seeds {res['seeds']}{partial}", "",
              "Mean MAE (bpm) on the scoring region: " + "; ".join(f"{k} {v:.2f}" for k, v in means.items()), "",
              f"E-H1 gap estimate: r = {res['H1_r']:.3f} [{res['H1_lo']:.3f}, {res['H1_hi']:.3f}], "
              f"mean absolute estimation error {res['H1_mae_est']:.2f} bpm", "",
              "```", T.drop(columns="setting").round(4).to_string(index=False), "```", "",
              "```", N.drop(columns="setting").round(3).to_string(index=False), "```", "",
              f"Recovery of the early-to-oracle gain by P: {res['recovery_pct']:.1f} %; gate rates: "
              + ", ".join(f"{k} {v:.2f}" for k, v in res["gate_rates"].items()), "",
              "Per-seed means:", "```", per_seed.round(3).to_string(), "```", ""]
    L += ["## Pre-registered decisions", ""]
    for r in out:
        L.append(f"- {r['setting']}: E-H1 {'SUPPORTED' if r['H1'] else 'NOT supported'}; "
                 f"E-H2 {'SUPPORTED' if r['H2'] else 'NOT supported'}; E-H3 {'SUPPORTED' if r['H3'] else 'NOT supported'}; "
                 f"E-H4 {'SUPPORTED' if r['H4'] else 'NOT supported'}")
    open(os.path.join(a.work, "E_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    if Ts:
        pd.concat(Ts).to_csv(os.path.join(a.work, "E_tests.csv"), index=False)
        pd.concat(Ns).to_csv(os.path.join(a.work, "E_noninferiority.csv"), index=False)
        pd.DataFrame([{k: v for k, v in r.items() if k != "gate_rates"} for r in out]).to_csv(
            os.path.join(a.work, "E_decisions.csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
