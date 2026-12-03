"""
manuscript_numbers.py
=====================
Collect, from a finished run, every number the manuscript quotes, so that the
text can be updated mechanically instead of by hand.

    python manuscript_numbers.py --results "C:\\ppg\\work\\seed42" --work "C:\\ppg\\work"

Writes, next to --work:
    manuscript_numbers.md    a readable list, section by section
    manuscript_numbers.json  the same values for scripted substitution
"""
import os, sys, json, glob, argparse
import numpy as np, pandas as pd

OPS = ["BASE", "OFFSET", "SOA", "AFP", "SOA_AFP", "HEAD", "FULL"]


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    res = os.path.abspath(a.results)
    work = os.path.abspath(a.work or os.path.dirname(res))
    T = lambda n: os.path.join(res, "tables", n)
    out = {}

    # ---- training summary -------------------------------------------------
    t0 = read(T("T0_training_summary.csv"))
    if t0 is not None:
        col = "best_val_mae" if "best_val_mae" in t0 else t0.columns[2]
        ep = "epochs_run" if "epochs_run" in t0 else t0.columns[3]
        out["training"] = dict(best_val_mae_min=float(t0[col].min()), best_val_mae_max=float(t0[col].max()),
                               epochs_max=int(t0[ep].max()), folds=int(len(t0)))

    # ---- per-subject MAE, distributed FP32 at C = 300 ---------------------
    ps = read(T("T1_per_subject_MAE_spread_float_C300.csv"))
    pc = read(T("T1_per_subject_MAE_chrono_float_C300.csv"))
    if ps is not None:
        sub = ps.iloc[:, 0]
        body = ps[ps.iloc[:, 0].astype(str).str.startswith("S")]
        out["per_subject_spread"] = {r.iloc[0]: {c: float(r[c]) for c in OPS if c in ps.columns}
                                     for _, r in body.iterrows()}
        base = body["BASE"].astype(float)
        afp = body["AFP"].astype(float)
        out["headline"] = dict(
            base_mean=float(base.mean()), base_sd=float(base.std(ddof=1)),
            base_min=float(base.min()), base_max=float(base.max()),
            base_spread_fold=float(base.max() / base.min()),
            afp_spread_mean=float(afp.mean()),
            afp_vs_base_rel_pct=float(100 * (base.mean() - afp.mean()) / base.mean()),
            subjects_improved=int((afp < base).sum()), n_subjects=int(len(body)))
        worst = body.loc[base.idxmax(), body.columns[0]]
        out["headline"]["worst_baseline_subject"] = str(worst)
    if pc is not None:
        bodyc = pc[pc.iloc[:, 0].astype(str).str.startswith("S")]
        out["headline"]["afp_chrono_mean"] = float(bodyc["AFP"].astype(float).mean())
        out["headline"]["protocol_rel_pct"] = float(
            100 * (out["headline"]["afp_chrono_mean"] - out["headline"]["afp_spread_mean"])
            / out["headline"]["afp_chrono_mean"])
        wins = (bodyc.set_index(bodyc.columns[0])["AFP"].astype(float)
                > body.set_index(body.columns[0])["AFP"].astype(float))
        out["headline"]["protocol_wins"] = int(wins.sum())

    # ---- statistics -------------------------------------------------------
    for name, key in [("T5_stats_vs_BASE_spread_float_C300.csv", "stats_vs_base_spread"),
                      ("T5_stats_vs_BASE_chrono_float_C300.csv", "stats_vs_base_chrono"),
                      ("T2_MAE_vs_calib_spread_float.csv", "budget_spread_float"),
                      ("T2_MAE_vs_calib_chrono_float.csv", "budget_chrono_float"),
                      ("T3_per_activity_MAE_spread_float_C300.csv", "activity_spread"),
                      ("T3_per_activity_MAE_chrono_float_C300.csv", "activity_chrono"),
                      ("T4_personalization_cost.csv", "cost"),
                      ("T6_int8_retention_spread_C300.csv", "int8_spread"),
                      ("T6_int8_retention_chrono_C300.csv", "int8_chrono"),
                      ("T7_agreement_spread_float_C300.csv", "agreement_spread"),
                      ("T8a_agreement_bootstrap_spread_float_C300.csv", "agreement_bootstrap"),
                      ("T8b_equivalence_spread_float_C300.csv", "equivalence"),
                      ("T9_grid_completeness.csv", "grid"),
                      ("T_dataset_summary.csv", "dataset")]:
        d = read(T(name))
        if d is not None:
            out[key] = json.loads(d.to_json(orient="records"))

    # ---- protocol contrast, computed here so it is always present ---------
    if ps is not None and pc is not None:
        from scipy.stats import wilcoxon
        rows = []
        for op in OPS[1:]:
            if op not in ps.columns:
                continue
            s = body.set_index(body.columns[0])[op].astype(float)
            c = bodyc.set_index(bodyc.columns[0])[op].astype(float).reindex(s.index)
            try:
                p = float(wilcoxon(c.values, s.values).pvalue)
            except Exception:
                p = float("nan")
            rows.append(dict(operator=op, spread=float(s.mean()), chrono=float(c.mean()),
                             delta=float(c.mean() - s.mean()),
                             reduction_pct=float(100 * (c.mean() - s.mean()) / c.mean()),
                             wins=int((c > s).sum()), wilcoxon_p=p))
        # Benjamini-Hochberg across the six operators
        rr = sorted(rows, key=lambda r: r["wilcoxon_p"])
        m = len(rr)
        prev = 1.0
        for i in range(m - 1, -1, -1):
            prev = min(prev, rr[i]["wilcoxon_p"] * m / (i + 1))
            rr[i]["bh_p"] = prev
        out["protocol_contrast"] = rows

    # ---- Bland-Altman, from the exported per-window files ------------------
    ba = {}
    for f in glob.glob(os.path.join(res, "origin_data", "F3_*.csv")):
        d = pd.read_csv(f)
        diff = d["diff_bpm"].values
        ba[os.path.basename(f)[3:-4]] = dict(
            n=int(len(d)), bias=float(diff.mean()),
            loa_low=float(d["LoA_low"].iloc[0]), loa_high=float(d["LoA_high"].iloc[0]),
            loa_width=float(d["LoA_high"].iloc[0] - d["LoA_low"].iloc[0]),
            mae=float(np.abs(diff).mean()), within5_pct=float(100 * (np.abs(diff) < 5).mean()))
    if ba:
        out["bland_altman"] = ba

    # ---- robustness summaries, if they exist ------------------------------
    for n in ["schedule_robustness_summary.txt", "multiseed_summary.txt"]:
        p = os.path.join(work, "robustness", n)
        if os.path.exists(p):
            out[n[:-4]] = open(p).read()

    json.dump(out, open(os.path.join(work, "manuscript_numbers.json"), "w"), indent=1)

    L = ["# Manuscript numbers", "", f"results folder: `{res}`", ""]
    def block(title, obj):
        L.append(f"## {title}")
        L.append("```")
        L.append(json.dumps(obj, indent=1)[:12000])
        L.append("```")
        L.append("")
    for k, v in out.items():
        block(k, v) if not isinstance(v, str) else (L.extend([f"## {k}", "```", v, "```", ""]))
    open(os.path.join(work, "manuscript_numbers.md"), "w").write("\n".join(L))
    print("written:", os.path.join(work, "manuscript_numbers.md"))
    print("written:", os.path.join(work, "manuscript_numbers.json"))
    if "headline" in out:
        h = out["headline"]
        print(f"\nBASE {h['base_mean']:.3f} bpm | AFP spread {h['afp_spread_mean']:.3f} "
              f"| AFP chrono {h.get('afp_chrono_mean', float('nan')):.3f} "
              f"| protocol {h.get('protocol_rel_pct', float('nan')):.1f} %")


if __name__ == "__main__":
    main()
