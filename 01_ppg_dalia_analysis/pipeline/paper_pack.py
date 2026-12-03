"""
paper_pack.py
=============
Collect, in ONE folder, everything needed to write the paper from this run:
numbers, tables, figure data, robustness summaries, and the provenance record.

    python paper_pack.py --work "C:\\ppg\\work" --primary-seed 42 --seeds 42 1 2

Creates <work>/paper_pack/ containing

    00_README.md            what is in here and where each number comes from
    00_ENVIRONMENT.txt      machine, python and package versions, timings
    manuscript_numbers.md   every number the paper quotes, in one place
    manuscript_numbers.json the same, machine readable
    tables/                 every results table of the primary seed, as CSV
    tables_markdown.md      the same tables rendered as markdown
    latex_data/             .dat files for the LaTeX figure package
    figures/                the PNG figures of the primary seed
    robustness/             schedule + seed robustness summaries and CSVs
    command_manifest.csv    every command that was run, with timings
    hpc_run_log.txt         the full console log
"""
import os, sys, json, glob, shutil, platform, argparse, datetime
import pandas as pd


def safe_copy(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--primary-seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    pack = os.path.join(work, "paper_pack")
    os.makedirs(pack, exist_ok=True)
    primary = os.path.join(work, f"seed{a.primary_seed}")

    # ---- tables -----------------------------------------------------------
    tdir = os.path.join(pack, "tables"); os.makedirs(tdir, exist_ok=True)
    md = ["# Tables (primary seed %d)" % a.primary_seed, ""]
    for f in sorted(glob.glob(os.path.join(primary, "tables", "*.csv"))):
        shutil.copy(f, os.path.join(tdir, os.path.basename(f)))
        try:
            d = pd.read_csv(f)
            md += [f"## {os.path.basename(f)}", "", d.to_markdown(index=False), ""]
        except Exception as e:
            md += [f"## {os.path.basename(f)} (could not render: {e})", ""]
    open(os.path.join(pack, "tables_markdown.md"), "w", encoding="utf-8").write("\n".join(md))

    # ---- paper_tables.md, figures, robustness -----------------------------
    safe_copy(os.path.join(primary, "paper_tables.md"), os.path.join(pack, "paper_tables.md"))
    fdir = os.path.join(pack, "figures"); os.makedirs(fdir, exist_ok=True)
    for f in glob.glob(os.path.join(primary, "figures", "*.png")):
        shutil.copy(f, os.path.join(fdir, os.path.basename(f)))
    rdir = os.path.join(pack, "robustness"); os.makedirs(rdir, exist_ok=True)
    for f in glob.glob(os.path.join(work, "robustness", "*")):
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(rdir, os.path.basename(f)))

    # ---- numbers, manifest, log ------------------------------------------
    for n in ["manuscript_numbers.md", "manuscript_numbers.json",
              "command_manifest.csv", "hpc_run_log.txt"]:
        safe_copy(os.path.join(work, n), os.path.join(pack, n))

    # ---- environment and provenance --------------------------------------
    lines = [f"generated       : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
             f"machine         : {platform.node()}   {platform.platform()}",
             f"python          : {sys.version.split()[0]}",
             f"work folder     : {work}",
             f"primary seed    : {a.primary_seed}",
             f"seeds           : {a.seeds}", ""]
    for m in ["tensorflow", "tf_keras", "numpy", "pandas", "scipy", "sklearn", "matplotlib"]:
        try:
            mod = __import__(m); lines.append(f"{m:12s} {getattr(mod,'__version__','?')}")
        except Exception:
            lines.append(f"{m:12s} not installed")
    try:
        import tensorflow as tf
        lines.append(f"\nGPUs            : {tf.config.list_physical_devices('GPU')}")
    except Exception:
        pass
    lines.append("")
    for s in a.seeds:
        d = os.path.join(work, f"seed{s}")
        done = glob.glob(os.path.join(d, "folds", "*", "done.json"))
        tot = 0.0
        for j in done:
            try:
                tot += json.load(open(j)).get("train_time_s", 0.0)
            except Exception:
                pass
        lines.append(f"seed {s:<3d}: {len(done)}/15 folds trained, total training {tot/3600:.2f} h")
    mf = os.path.join(work, "command_manifest.csv")
    if os.path.exists(mf):
        lines.append("\nstage timings (minutes):")
        try:
            for _, r in pd.read_csv(mf).iterrows():
                lines.append(f"  {r['stage']:<20s} {float(r['minutes']):8.1f}   exit {r['exit_code']}")
        except Exception:
            pass
    open(os.path.join(pack, "00_ENVIRONMENT.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # ---- readme -----------------------------------------------------------
    readme = f"""# Paper pack - everything needed to write the paper from this run

Primary seed (the run whose numbers the paper quotes): **{a.primary_seed}**
Seeds run in total: {a.seeds}

| File / folder | What it is | Which part of the paper it feeds |
|---|---|---|
| `manuscript_numbers.md` / `.json` | every number the manuscript quotes, collected from the result tables | all of Section VI, the abstract and the conclusion |
| `tables/` + `tables_markdown.md` | every results table as CSV and as markdown | Tables III-XIV |
| `paper_tables.md` | the report stage's own summary of the run | cross-check |
| `latex_data/` | `.dat` files for the LaTeX figure package | Figs. 3-8 (copy over the package's `data\\` folder, then run `build.bat`) |
| `figures/` | the PNG figures this run produced | quick visual check |
| `robustness/schedule_robustness_summary.txt` + CSVs | 30 random calibration schedules per subject | the new schedule-robustness subsection |
| `robustness/seed_comparison.txt` + `.csv` | BASE / contiguous AFP / distributed AFP per seed | the new seed-robustness subsection |
| `robustness/multiseed_*` | optional personalization-seed study | same subsection, if run |
| `00_ENVIRONMENT.txt` | machine, package versions, per-seed training time, stage timings | the reproducibility statement (Section V-B) |
| `command_manifest.csv` | every command that was run, with exit code and minutes | the reproducibility statement |
| `hpc_run_log.txt` | the full console output of everything | evidence; also where any error would be visible |

## How the figures are rebuilt
1. Unzip `Paper2_LaTeX_Figures.zip`.
2. Copy everything from `latex_data/` into its `data\\` folder, replacing what is there.
3. Run `build.bat`. The Bland-Altman annotations (bias, limits of agreement, MAE)
   are listed in `latex_data/F3_annotations.txt` and go into `fig5_bland_altman.tex`.

## Note
The numbers in this pack come from a fresh run in one environment. They will
differ slightly from the earlier results, because TensorFlow is not bitwise
deterministic. The paper's structure does not change; the values do.
"""
    open(os.path.join(pack, "00_README.md"), "w", encoding="utf-8").write(readme)
    print("paper pack written to", pack)
    for root, dirs, files in os.walk(pack):
        rel = os.path.relpath(root, pack)
        print(f"  {rel if rel!='.' else '.'}: {len(files)} files")


if __name__ == "__main__":
    main()
