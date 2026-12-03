"""
ppgp/report.py
==============
Collects the per-fold prediction files and produces every table and figure of
the paper (results/tables/*.csv, results/paper_tables.md, results/figures/*.png).
"""
import os
import glob
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

TAB = os.path.join(C.OUTPUT_ROOT, "tables")
FIG = os.path.join(C.OUTPUT_ROOT, "figures")


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    r = np.corrcoef(y, p)[0, 1] if len(y) > 2 and y.std() > 0 and p.std() > 0 else np.nan
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), r=r, bias=e.mean(),
                LoA_low=e.mean() - 1.96 * e.std(), LoA_high=e.mean() + 1.96 * e.std(),
                pct_within_5bpm=100.0 * np.mean(np.abs(e) <= 5), n=len(y))


def _bh(p):
    """Benjamini-Hochberg adjusted p-values (returns an array the same length)."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    q = p[ok]
    if q.size == 0:
        return out
    k = q.size
    order = np.argsort(q)
    adj = np.empty(k)
    for rank, i in enumerate(order, 1):
        adj[i] = q[i] * k / rank
    for i in range(k - 1, 0, -1):
        adj[order[i - 1]] = min(adj[order[i - 1]], adj[order[i]])
    out[ok] = np.minimum(adj, 1.0)
    return out


def bootstrap_agreement(df, prot, prec, c_def, methods, n_boot=1000, seed=0):
    """Resample SUBJECTS (not windows) and recompute the agreement metrics.

    The pooled windows overlap 4x and are clustered in a handful of subjects, so a
    naive pooled confidence interval overstates precision by a large factor.
    """
    rng = np.random.default_rng(seed)
    per = {}
    for m in methods:
        c = 0 if m == "BASE" else c_def
        d = df[(df.protocol == prot) & (df.precision == prec) & (df.method == m) & (df.calib_sec == c)]
        if not len(d):
            continue
        per[m] = {s: (g.y_pred.values - g.y_true.values) for s, g in d.groupby("subject")}
    if not per:
        return pd.DataFrame()
    subs = sorted(next(iter(per.values())).keys())
    idx = rng.integers(0, len(subs), size=(n_boot, len(subs)))
    rows = []
    for m, bysub in per.items():
        loa, w5, mae = [], [], []
        for r_ in idx:
            e = np.concatenate([bysub[subs[i]] for i in r_ if subs[i] in bysub])
            loa.append(2 * 1.96 * e.std())
            w5.append(100.0 * (np.abs(e) <= 5).mean())
            mae.append(np.abs(e).mean())
        e_all = np.concatenate([bysub[s] for s in subs if s in bysub])
        rows.append(dict(method=m,
                         MAE=np.abs(e_all).mean(),
                         MAE_lo=np.percentile(mae, 2.5), MAE_hi=np.percentile(mae, 97.5),
                         LoA_width=2 * 1.96 * e_all.std(),
                         LoA_width_lo=np.percentile(loa, 2.5), LoA_width_hi=np.percentile(loa, 97.5),
                         pct_within_5bpm=100.0 * (np.abs(e_all) <= 5).mean(),
                         within5_lo=np.percentile(w5, 2.5), within5_hi=np.percentile(w5, 97.5),
                         n_subjects=len(subs)))
    return pd.DataFrame(rows)


def equivalence_tests(sub, base, c_def, pairs, margin, complete=None):
    """Two one-sided tests for each requested operator pair.

    'Not significantly different' is not evidence of equivalence.  TOST against a
    prespecified margin is.  The margin must be declared before looking (config).
    """
    rows = []
    for a, b in pairs:
        sa = sub[(sub.method == a) & (sub.calib_sec == c_def)].set_index("subject").MAE
        sb = sub[(sub.method == b) & (sub.calib_sec == c_def)].set_index("subject").MAE
        common = sa.index.intersection(sb.index)
        if complete:
            common = common.intersection(pd.Index(complete))
        if len(common) < 3:
            continue
        d = (sa[common] - sb[common]).values
        n = len(d)
        se = d.std(ddof=1) / np.sqrt(n)
        if se == 0:
            continue
        p_lo = stats.ttest_1samp(d + margin, 0, alternative="greater").pvalue
        p_hi = stats.ttest_1samp(d - margin, 0, alternative="less").pvalue
        p = max(p_lo, p_hi)
        ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=se)
        rows.append(dict(operator_A=a, operator_B=b, n_subjects=n, mean_diff_bpm=d.mean(),
                         ci95_lo=ci[0], ci95_hi=ci[1], margin_bpm=margin,
                         tost_p=p, equivalent=bool(p < 0.05),
                         paired_t_p=stats.ttest_rel(sa[common], sb[common]).pvalue))
    return pd.DataFrame(rows)


def load_predictions():
    files = sorted(glob.glob(os.path.join(C.OUTPUT_ROOT, "folds", "fold_*", "predictions.csv")))
    if not files:
        raise FileNotFoundError("no predictions.csv found - run the personalize stage first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    costs = pd.concat([pd.read_csv(f.replace("predictions.csv", "cost.csv")) for f in files], ignore_index=True)
    return df, costs


def per_subject_mae(df):
    g = df.groupby(["protocol", "precision", "method", "calib_sec", "subject"])
    return g.apply(lambda d: np.mean(np.abs(d.y_pred - d.y_true))).rename("MAE").reset_index()


def _base_rows(ps, protocol, precision):
    return ps[(ps.protocol == protocol) & (ps.precision == precision) & (ps.method == "BASE")].set_index("subject").MAE


def _fmt(m, s):
    return f"{m:.2f} ± {s:.2f}"


def complete_case_subjects(ps, protocols, calibs, methods):
    """Subjects that have EVERY protocol x precision x method x budget cell.

    Aggregating over a ragged grid is how the v1 study came to compare a
    12-subject personalized mean against a 15-subject baseline.  Every
    budget-dependent table is restricted to this set.
    """
    need = set()
    for prot in protocols:
        for prec in ps.precision.unique():
            for m in methods:
                if m == "BASE":
                    need.add((prot, prec, m, 0))
                else:
                    for c in calibs:
                        need.add((prot, prec, m, c))
    ok = []
    for s, d in ps.groupby("subject"):
        have = set(zip(d.protocol, d.precision, d.method, d.calib_sec))
        if need <= have:
            ok.append(s)
    return sorted(ok), need


def grid_audit(ps, protocols, calibs, methods, verbose=1):
    """Report which subject x condition cells are missing. Returns (df, complete)."""
    complete, need = complete_case_subjects(ps, protocols, calibs, methods)
    rows = []
    for s, d in ps.groupby("subject"):
        have = set(zip(d.protocol, d.precision, d.method, d.calib_sec))
        miss = need - have
        budgets = sorted(set(c for c in d.calib_sec.unique() if c > 0))
        rows.append(dict(subject=s, n_cells_present=len(have & need), n_cells_required=len(need),
                         n_missing=len(miss), budgets_present=str(budgets),
                         complete=s in complete))
    audit = pd.DataFrame(rows).sort_values("subject")
    if verbose and not audit.complete.all():
        bad = audit[~audit.complete]
        print("!" * 72)
        print(f"[report] WARNING: the experiment grid is RAGGED. "
              f"{len(bad)} of {len(audit)} subjects are incomplete:")
        for _, x in bad.iterrows():
            print(f"    {x.subject}: {x.n_missing} missing cells, budgets present {x.budgets_present}")
        print(f"[report] Budget-dependent tables use the {len(complete)} complete subjects only.")
        print(f"[report] Finish the missing runs before quoting any budget comparison.")
        print("!" * 72)
    return audit, complete


def build_all(verbose=1):
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    df, costs = load_predictions()
    ps = per_subject_mae(df)
    protocols = sorted(df.protocol.unique())
    calibs = sorted(c for c in df.calib_sec.unique() if c > 0)
    methods = [m for m in C.METHODS if m in df.method.unique()]
    c_def = min(calibs, key=lambda c: abs(c - C.DEFAULT_CALIB_SEC))
    audit, complete = grid_audit(ps, protocols, calibs, methods, verbose)
    audit.to_csv(os.path.join(TAB, "T9_grid_completeness.csv"), index=False)
    n_test = int(costs.n_test_windows.iloc[0]) if "n_test_windows" in costs.columns else -1
    split_desc = (f"calibration region = first {C.CAL_FRACTION:.0%} of each recording; "
                  f"test region = the remainder (+{C.WIN_SEC:.0f} s guard), identical for every "
                  f"protocol and every budget"
                  if not getattr(C, "LEGACY_SPLIT_V1", False) else
                  f"LEGACY v1 split - chrono tests t0 >= {C.TEST_START_SEC} s, spread tests outside "
                  f"its blocks (DIFFERENT test sets; results are confounded)")
    md = ["# Auto-generated result tables", "",
          f"Subjects: {df.subject.nunique()}  |  complete-grid subjects: {len(complete)}  |  "
          f"protocols: {protocols}  |  calibration seconds: {calibs}  |  default C = {c_def} s", "",
          f"Split: {split_desc}.", ""]
    if not audit.complete.all():
        inc = list(audit[~audit.complete].subject)
        md += [f"> **WARNING - ragged grid.** {len(inc)} subject(s) are incomplete ({', '.join(inc)}). "
               f"Every budget-dependent table below is restricted to the {len(complete)} complete "
               f"subjects, and the `n` column records this. See `T9_grid_completeness.csv`.", ""]
    summary = {}

    for prot in protocols:
        for prec in ["float", "int8"]:
            sub = ps[(ps.protocol == prot) & (ps.precision == prec)]
            if sub.empty:
                continue
            base = _base_rows(ps, prot, prec)
            # ---- T1 per-subject table at default C
            t1 = pd.DataFrame({"BASE": base})
            for m in methods:
                if m == "BASE":
                    continue
                s = sub[(sub.method == m) & (sub.calib_sec == c_def)].set_index("subject").MAE
                t1[m] = s
            t1.loc["mean"] = t1.mean()
            t1.loc["std"] = t1.iloc[:-1].std()
            t1.to_csv(os.path.join(TAB, f"T1_per_subject_MAE_{prot}_{prec}_C{c_def}.csv"), float_format="%.3f")
            md += [f"## T1 - per-subject MAE (bpm), protocol={prot}, precision={prec}, C={c_def}s", "",
                   t1.round(3).to_markdown(), ""]
            # ---- T2 MAE vs calibration length
            # restricted to the complete-grid subjects so that the baseline and every
            # operator are averaged over EXACTLY the same people at every budget
            cc = [s for s in complete if s in base.index]
            base_cc = base.loc[cc]
            t2 = pd.DataFrame(index=calibs)
            t2["n"] = [len(cc)] * len(calibs)
            t2["BASE"] = [_fmt(base_cc.mean(), base_cc.std())] * len(calibs)
            for m in methods:
                if m == "BASE":
                    continue
                vals = []
                for c in calibs:
                    s = sub[(sub.method == m) & (sub.calib_sec == c)].set_index("subject").MAE
                    s = s.loc[[x for x in cc if x in s.index]]
                    vals.append(_fmt(s.mean(), s.std()) if len(s) == len(cc) and len(s) else "-")
                t2[m] = vals
            t2.index.name = "calib_sec"
            t2.to_csv(os.path.join(TAB, f"T2_MAE_vs_calib_{prot}_{prec}.csv"))
            md += [f"## T2 - mean ± std MAE (bpm) over subjects vs calibration length, protocol={prot}, precision={prec}", "",
                   t2.to_markdown(), ""]
            # ---- T5 statistics vs BASE at default C
            rows = []
            for m in methods:
                if m == "BASE":
                    continue
                s = sub[(sub.method == m) & (sub.calib_sec == c_def)].set_index("subject").MAE
                common = base.index.intersection(s.index)
                if len(common) < 2:
                    continue
                d = s[common] - base[common]
                try:
                    w_p = stats.wilcoxon(s[common], base[common]).pvalue if np.any(d != 0) else 1.0
                except ValueError:
                    w_p = np.nan
                t_p = stats.ttest_rel(s[common], base[common]).pvalue
                rows.append(dict(method=m, n_subjects=len(common), base_MAE=base[common].mean(), MAE=s[common].mean(),
                                 delta_MAE=d.mean(), rel_improvement_pct=100 * (base[common].mean() - s[common].mean()) / base[common].mean(),
                                 wins=int((d < 0).sum()), wilcoxon_p=w_p, paired_t_p=t_p))
            t5 = pd.DataFrame(rows)
            # Benjamini-Hochberg across the operator family, for each test
            for col, out in [("wilcoxon_p", "wilcoxon_p_BH"), ("paired_t_p", "paired_t_p_BH")]:
                if len(t5) and col in t5:
                    t5[out] = _bh(t5[col].values)
            t5.to_csv(os.path.join(TAB, f"T5_stats_vs_BASE_{prot}_{prec}_C{c_def}.csv"), index=False, float_format="%.4f")
            md += [f"## T5 - statistics vs BASE, protocol={prot}, precision={prec}, C={c_def}s", "",
                   t5.round(4).to_markdown(index=False) if len(t5) else "(n/a)", ""]
            if len(t5):
                summary[(prot, prec)] = t5.sort_values("MAE").iloc[0].method
            # ---- overall agreement metrics (pooled windows) at default C
            rows = []
            for m in methods:
                c = 0 if m == "BASE" else c_def
                d = df[(df.protocol == prot) & (df.precision == prec) & (df.method == m) & (df.calib_sec == c)]
                if len(d):
                    rows.append(dict(method=m, **metrics(d.y_true, d.y_pred)))
            t7 = pd.DataFrame(rows)
            t7.to_csv(os.path.join(TAB, f"T7_agreement_{prot}_{prec}_C{c_def}.csv"), index=False, float_format="%.3f")
            md += [f"## T7 - pooled agreement metrics (Bland-Altman), protocol={prot}, precision={prec}, C={c_def}s", "",
                   t7.round(3).to_markdown(index=False), ""]
            md += ["Pooled windows overlap (8 s window, 2 s hop) and are clustered within subjects, so the "
                   "naive pooled interval is far too narrow. T8 gives subject-level bootstrap intervals.", ""]

            # ---- T8a subject-cluster bootstrap of the agreement metrics
            t8a = bootstrap_agreement(df, prot, prec, c_def, methods, n_boot=C.N_BOOTSTRAP)
            if len(t8a):
                t8a.to_csv(os.path.join(TAB, f"T8a_agreement_bootstrap_{prot}_{prec}_C{c_def}.csv"),
                           index=False, float_format="%.3f")
                md += [f"## T8a - subject-cluster bootstrap of agreement ({C.N_BOOTSTRAP} resamples of the "
                       f"{df.subject.nunique()} subjects), protocol={prot}, precision={prec}, C={c_def}s", "",
                       t8a.round(3).to_markdown(index=False), ""]

            # ---- T8b equivalence (TOST) between operator pairs
            t8b = equivalence_tests(sub, base, c_def, C.TOST_PAIRS, C.TOST_MARGIN_BPM, complete)
            if len(t8b):
                t8b.to_csv(os.path.join(TAB, f"T8b_equivalence_{prot}_{prec}_C{c_def}.csv"),
                           index=False, float_format="%.4f")
                md += [f"## T8b - equivalence (TOST) at a prespecified margin of "
                       f"±{C.TOST_MARGIN_BPM} bpm, protocol={prot}, precision={prec}, C={c_def}s", "",
                       t8b.round(4).to_markdown(index=False), ""]
            # ---- T3 per-activity MAE at default C
            rows = []
            for a in sorted(df.activity.unique()):
                row = dict(activity=C.ACTIVITY_NAMES.get(int(a), str(a)))
                for m in methods:
                    c = 0 if m == "BASE" else c_def
                    d = df[(df.protocol == prot) & (df.precision == prec) & (df.method == m) & (df.calib_sec == c) & (df.activity == a)]
                    row[m] = np.mean(np.abs(d.y_pred - d.y_true)) if len(d) else np.nan
                row["n_windows"] = int(len(d))
                rows.append(row)
            t3 = pd.DataFrame(rows)
            t3.to_csv(os.path.join(TAB, f"T3_per_activity_MAE_{prot}_{prec}_C{c_def}.csv"), index=False, float_format="%.3f")
            md += [f"## T3 - per-activity MAE (bpm), protocol={prot}, precision={prec}, C={c_def}s", "",
                   t3.round(3).to_markdown(index=False), ""]

        # ---- T6 INT8 retention
        if "int8" in ps.precision.unique():
            rows = []
            for m in methods:
                c = 0 if m == "BASE" else c_def
                f = ps[(ps.protocol == prot) & (ps.precision == "float") & (ps.method == m) & (ps.calib_sec == c)].MAE
                q = ps[(ps.protocol == prot) & (ps.precision == "int8") & (ps.method == m) & (ps.calib_sec == c)].MAE
                if len(f) and len(q):
                    rows.append(dict(method=m, float_MAE=f.mean(), int8_MAE=q.mean(), delta=q.mean() - f.mean()))
            t6 = pd.DataFrame(rows)
            t6.to_csv(os.path.join(TAB, f"T6_int8_retention_{prot}_C{c_def}.csv"), index=False, float_format="%.3f")
            md += [f"## T6 - INT8 retention (mean MAE over subjects), protocol={prot}, C={c_def}s", "",
                   t6.round(3).to_markdown(index=False), ""]

    # ---- T4 cost
    t4 = costs[costs.calib_sec.isin([0, c_def])].groupby("method").agg(
        n_params_updated=("n_params_updated", "max"), delta_KB_fp32=("delta_bytes_fp32", lambda s: s.max() / 1024),
        personalize_time_s=("personalize_time_s", "mean"), tflite_KB=("tflite_bytes", lambda s: s.max() / 1024),
        tflite_ms_per_window=("tflite_ms_per_window", "mean")).reindex(methods)
    n_total = None
    try:
        with open(glob.glob(os.path.join(C.OUTPUT_ROOT, "folds", "fold_*", "done.json"))[0]) as f:
            n_total = json.load(f)["n_params"]
    except Exception:
        pass
    if n_total:
        t4["pct_of_model_params"] = 100.0 * t4.n_params_updated / n_total
    t4.to_csv(os.path.join(TAB, "T4_personalization_cost.csv"), float_format="%.3f")
    md += ["## T4 - personalization cost", "", t4.round(3).to_markdown(), ""]
    if n_total:
        md += [f"Total model parameters: {n_total}", ""]

    # ---- training summary
    rows = []
    for f in sorted(glob.glob(os.path.join(C.OUTPUT_ROOT, "folds", "fold_*", "done.json"))):
        with open(f) as fh:
            rows.append(json.load(fh))
    t0 = pd.DataFrame(rows)[["test", "val", "best_val_mae", "epochs_run", "train_time_s", "n_params"]]
    t0.to_csv(os.path.join(TAB, "T0_training_summary.csv"), index=False, float_format="%.3f")
    md += ["## T0 - LOSO base training summary", "", t0.round(3).to_markdown(index=False), ""]

    with open(os.path.join(C.OUTPUT_ROOT, "paper_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    make_figures(df, ps, calibs, methods, c_def, summary)
    if verbose:
        print("[report] tables ->", TAB)
        print("[report] figures ->", FIG)
        print("[report] markdown ->", os.path.join(C.OUTPUT_ROOT, "paper_tables.md"))
        print("\n".join(md[:60]))
    return summary




# ---------------------------------------------------------------------------
# Figures: every figure is ONE multi-panel image (protocols x precisions, all
# operators in the same axes).  In addition every figure's data is exported to
# results/origin_data/ (CSV per panel + one Excel workbook with one sheet per
# panel, columns laid out as X | Y | yErr ... ) so the figures can be redrawn
# in OriginLab by copy-paste.
# ---------------------------------------------------------------------------
ORIG = os.path.join(C.OUTPUT_ROOT, "origin_data")
COLORS = {"BASE": "#000000", "OFFSET": "#7f7f7f", "SOA": "#1f77b4", "AFP": "#d62728",
          "SOA_AFP": "#9467bd", "HEAD": "#2ca02c", "FULL": "#ff7f0e"}
MARKERS = {"BASE": "s", "OFFSET": "v", "SOA": "o", "AFP": "D", "SOA_AFP": "^", "HEAD": "x", "FULL": "+"}
LABEL = {"float": "FP32", "int8": "INT8", "chrono": "Chrono (calibrate once)", "spread": "Spread (calibrate a few times)"}


def _style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 100})


class OriginBook:
    """Collects one DataFrame per panel and writes CSVs + a single .xlsx workbook."""

    def __init__(self):
        os.makedirs(ORIG, exist_ok=True)
        self.sheets = []

    def add(self, name, frame):
        frame.to_csv(os.path.join(ORIG, f"{name}.csv"), index=False, float_format="%.4f")
        self.sheets.append((name[:31], frame))

    def close(self):
        try:
            with pd.ExcelWriter(os.path.join(ORIG, "origin_plot_data.xlsx")) as xw:
                for n, f in self.sheets:
                    f.to_excel(xw, sheet_name=n, index=False)
        except Exception as e:      # openpyxl missing -> CSVs are still there
            print("[report] xlsx export skipped:", e)


def make_figures(df, ps, calibs, methods, c_def, summary):
    _style()
    book = OriginBook()
    prots = [p for p in ["chrono", "spread"] if p in df.protocol.unique()]
    precs = [p for p in ["float", "int8"] if p in df.precision.unique()]
    nP, nQ = len(prots), len(precs)
    pers = [m for m in methods if m != "BASE"]

    # ---------------- F1: MAE vs calibration length (rows = precision, cols = protocol)
    fig, axes = plt.subplots(nQ, nP, figsize=(3.6 * nP, 2.9 * nQ), squeeze=False, sharey="row")
    for qi, prec in enumerate(precs):
        for pi, prot in enumerate(prots):
            ax = axes[qi][pi]
            sub = ps[(ps.protocol == prot) & (ps.precision == prec)]
            base = _base_rows(ps, prot, prec)
            frame = pd.DataFrame({"calib_sec": calibs})
            frame["BASE_mean"] = base.mean()
            frame["BASE_std"] = base.std()
            ax.axhline(base.mean(), color=COLORS["BASE"], ls="--", lw=1.2, label="BASE")
            for m in pers:
                mu = [sub[(sub.method == m) & (sub.calib_sec == c)].MAE.mean() for c in calibs]
                sd = [sub[(sub.method == m) & (sub.calib_sec == c)].MAE.std() for c in calibs]
                nn = [max(1, sub[(sub.method == m) & (sub.calib_sec == c)].MAE.count()) for c in calibs]
                # error bars are the STANDARD ERROR of the subject mean, which is
                # what the figure captions state.  The per-subject standard
                # deviation is still exported in the CSV as "<method>_std".
                se = [x / np.sqrt(k) for x, k in zip(sd, nn)]
                frame[f"{m}_mean"], frame[f"{m}_std"] = mu, sd
                frame[f"{m}_sem"] = se
                ax.errorbar(calibs, mu, yerr=se, color=COLORS[m], marker=MARKERS[m], ms=4, lw=1.2,
                            capsize=2.5, label=m)
            ax.set_title(f"{LABEL[prot]} — {LABEL[prec]}")
            ax.set_xlabel("Calibration data C (s)")
            if pi == 0:
                ax.set_ylabel("MAE (bpm), mean ± std over subjects")
            ax.set_xticks(calibs)
            ax.grid(alpha=.3)
            book.add(f"F1_{prot}_{prec}", frame)
    axes[0][0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F1_mae_vs_calib.png"), dpi=300)
    plt.close(fig)

    # ---------------- F2: per-subject MAE, all operators, C = c_def (rows = precision, cols = protocol)
    fig, axes = plt.subplots(nQ, nP, figsize=(4.6 * nP, 2.9 * nQ), squeeze=False, sharey="row")
    for qi, prec in enumerate(precs):
        for pi, prot in enumerate(prots):
            ax = axes[qi][pi]
            sub = ps[(ps.protocol == prot) & (ps.precision == prec)]
            base = _base_rows(ps, prot, prec)
            subjects = [x for x in C.SUBJECTS if x in base.index]
            frame = pd.DataFrame({"subject": subjects, "BASE": base[subjects].values})
            for m in pers:
                s = sub[(sub.method == m) & (sub.calib_sec == c_def)].set_index("subject").MAE
                frame[m] = [s.get(x, np.nan) for x in subjects]
            cols = ["BASE"] + pers
            w = 0.8 / len(cols)
            x = np.arange(len(subjects))
            for k, m in enumerate(cols):
                ax.bar(x + (k - (len(cols) - 1) / 2) * w, frame[m], w, color=COLORS[m], label=m, edgecolor="none")
            ax.set_xticks(x)
            ax.set_xticklabels(subjects, rotation=45)
            ax.set_title(f"{LABEL[prot]} — {LABEL[prec]}, C = {c_def} s")
            if pi == 0:
                ax.set_ylabel("MAE (bpm)")
            ax.grid(axis="y", alpha=.3)
            book.add(f"F2_{prot}_{prec}", frame)
    axes[0][0].legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F2_per_subject.png"), dpi=300)
    plt.close(fig)

    # ---------------- F4: per-activity MAE, all operators (rows = precision, cols = protocol)
    acts = sorted(df.activity.unique())
    names = [C.ACTIVITY_NAMES.get(int(a), str(a)) for a in acts]
    fig, axes = plt.subplots(nQ, nP, figsize=(4.6 * nP, 2.9 * nQ), squeeze=False, sharey="row")
    for qi, prec in enumerate(precs):
        for pi, prot in enumerate(prots):
            ax = axes[qi][pi]
            frame = pd.DataFrame({"activity": names})
            n_win = []
            for m in ["BASE"] + pers:
                c = 0 if m == "BASE" else c_def
                vals = []
                for a in acts:
                    d = df[(df.protocol == prot) & (df.precision == prec) & (df.method == m) & (df.calib_sec == c) & (df.activity == a)]
                    vals.append(np.mean(np.abs(d.y_pred - d.y_true)) if len(d) else np.nan)
                    if m == "BASE":
                        n_win.append(len(d))
                frame[m] = vals
            frame["n_windows"] = n_win
            cols = ["BASE"] + pers
            w = 0.8 / len(cols)
            x = np.arange(len(acts))
            for k, m in enumerate(cols):
                ax.bar(x + (k - (len(cols) - 1) / 2) * w, frame[m], w, color=COLORS[m], label=m, edgecolor="none")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=45, ha="right")
            ax.set_title(f"{LABEL[prot]} — {LABEL[prec]}, C = {c_def} s")
            if pi == 0:
                ax.set_ylabel("MAE (bpm)")
            ax.grid(axis="y", alpha=.3)
            book.add(f"F4_{prot}_{prec}", frame)
    axes[0][0].legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F4_per_activity.png"), dpi=300)
    plt.close(fig)

    # ---------------- F3: Bland-Altman, BASE vs best operator (rows = protocol), FP32
    prec = "float" if "float" in precs else precs[0]
    fig, axes = plt.subplots(nP, 2, figsize=(8.4, 3.5 * nP), squeeze=False, sharey=True)
    for pi, prot in enumerate(prots):
        best = summary.get((prot, prec)) or pers[0]
        for ci, (m, c) in enumerate([("BASE", 0), (best, c_def)]):
            ax = axes[pi][ci]
            d = df[(df.protocol == prot) & (df.precision == prec) & (df.method == m) & (df.calib_sec == c)]
            e = (d.y_pred - d.y_true).values
            mean_ = ((d.y_pred + d.y_true) / 2).values
            ax.scatter(mean_, e, s=2.5, alpha=.25, color=COLORS[m])
            for v, ls in [(e.mean(), "-"), (e.mean() + 1.96 * e.std(), "--"), (e.mean() - 1.96 * e.std(), "--")]:
                ax.axhline(v, color="r", ls=ls, lw=1)
            tag = m if m == "BASE" else f"{m} (C = {c_def} s)"
            ax.set_title(f"{LABEL[prot]} — {tag}\nbias {e.mean():.2f} bpm, LoA ±{1.96 * e.std():.2f} bpm", fontsize=8.5)
            ax.set_xlabel("(estimate + reference) / 2  (bpm)")
            if ci == 0:
                ax.set_ylabel("estimate − reference (bpm)")
            ax.grid(alpha=.3)
            book.add(f"F3_{prot}_{m}", pd.DataFrame({"subject": d.subject.values, "mean_bpm": mean_, "diff_bpm": e,
                                                     "bias": e.mean(), "LoA_low": e.mean() - 1.96 * e.std(),
                                                     "LoA_high": e.mean() + 1.96 * e.std()}))
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    fig.savefig(os.path.join(FIG, "F3_bland_altman.png"), dpi=300)
    plt.close(fig)

    # ---------------- F5: FP32 vs INT8 per operator (cols = protocol)
    if "int8" in precs and "float" in precs:
        fig, axes = plt.subplots(1, nP, figsize=(3.8 * nP, 2.9), squeeze=False, sharey=True)
        for pi, prot in enumerate(prots):
            ax = axes[0][pi]
            f_ = ps[(ps.protocol == prot) & (ps.precision == "float") & (ps.calib_sec.isin([0, c_def]))].groupby("method").MAE
            q_ = ps[(ps.protocol == prot) & (ps.precision == "int8") & (ps.calib_sec.isin([0, c_def]))].groupby("method").MAE
            ms = [m for m in methods if m in f_.mean().index and m in q_.mean().index]
            frame = pd.DataFrame({"method": ms, "FP32_mean": f_.mean()[ms].values, "FP32_std": f_.std()[ms].values,
                                  "INT8_mean": q_.mean()[ms].values, "INT8_std": q_.std()[ms].values})
            x = np.arange(len(ms))
            n_fp = np.sqrt(np.maximum(1, f_.count()[ms].values))
            n_q = np.sqrt(np.maximum(1, q_.count()[ms].values))
            frame["FP32_sem"] = frame.FP32_std.values / n_fp
            frame["INT8_sem"] = frame.INT8_std.values / n_q
            # standard error, matching the caption (see the note in F1)
            ax.bar(x - 0.2, frame.FP32_mean, 0.4, yerr=frame.FP32_sem, capsize=2, color="#4c72b0", label="FP32")
            ax.bar(x + 0.2, frame.INT8_mean, 0.4, yerr=frame.INT8_sem, capsize=2, color="#dd8452", label="INT8 (TFLite)")
            ax.set_xticks(x)
            ax.set_xticklabels(ms, rotation=30, ha="right")
            ax.set_title(f"{LABEL[prot]}, C = {c_def} s")
            if pi == 0:
                ax.set_ylabel("MAE (bpm), mean ± std over subjects")
            ax.grid(axis="y", alpha=.3)
            book.add(f"F5_{prot}", frame)
        axes[0][0].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "F5_int8_retention.png"), dpi=300)
        plt.close(fig)

    # ---------------- F6: training curves of every fold in one plot
    hist = sorted(glob.glob(os.path.join(C.OUTPUT_ROOT, "folds", "fold_*", "history.json")))
    if hist:
        fig, ax = plt.subplots(figsize=(4.2, 2.9))
        frame = pd.DataFrame()
        for h in hist:
            name = os.path.basename(os.path.dirname(h)).replace("fold_", "")
            with open(h) as fh:
                hh = json.load(fh)
            ax.plot(range(1, len(hh["val_mae"]) + 1), hh["val_mae"], lw=1, label=name)
            frame = pd.concat([frame, pd.DataFrame({"fold": name, "epoch": range(1, len(hh["val_mae"]) + 1),
                                                    "train_mae": hh["mae"], "val_mae": hh["val_mae"]})])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation MAE (bpm)")
        ax.set_title("LOSO base training, all folds")
        ax.grid(alpha=.3)
        ax.legend(ncol=3, fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "F6_training_curves.png"), dpi=300)
        plt.close(fig)
        book.add("F6_training_curves", frame)

    book.close()
