"""
run_all_stages.py
=================
Runs every stage of the study one after another, records exactly what was run,
and leaves behind a log from which the paper can be written.

    python run_all_stages.py                       (default: seeds 42 1 2)
    python run_all_stages.py --seeds 42 1 2 3
    python run_all_stages.py --skip full-study-seeds      (re-do only the rest)

Produces, in the work folder:
    hpc_run_log.txt          every command and all its console output
    command_manifest.csv     one row per command: start, end, minutes, exit code
    paper_pack/              everything needed to write the paper (see paper_pack.py)
    hpc_results.zip          the one file to carry back
"""
import os, sys, csv, time, subprocess, argparse, datetime, platform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PY = sys.executable
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, log, manifest, label):
    line = " ".join(cmd)
    head = f"\n{'='*78}\n[{ts()}]  {label}\n$ {line}\n{'='*78}\n"
    print(head.strip(), flush=True)
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        f.write(head)
        f.flush()
        t0 = time.time()
        p = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60.0
        f.write(f"\n[{ts()}]  {label} finished, exit code {p.returncode}, {dt:.1f} min\n")
    with open(manifest, "a", newline="", encoding="utf-8") as m:
        csv.writer(m).writerow([label, line, ts(), f"{dt:.2f}", p.returncode])
    print(f"    -> exit {p.returncode}, {dt:.1f} min", flush=True)
    return p.returncode


def main():
    import hpc_paths as HP
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--primary-seed", type=int, default=42)
    ap.add_argument("--n-schedules", type=int, default=30)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--work", default=HP.WORK_ROOT)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    log = os.path.join(work, "hpc_run_log.txt")
    manifest = os.path.join(work, "command_manifest.csv")
    if not os.path.exists(manifest):
        with open(manifest, "w", newline="", encoding="utf-8") as m:
            csv.writer(m).writerow(["stage", "command", "finished_at", "minutes", "exit_code"])
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n\n{'#'*78}\n# RUN STARTED {ts()}\n"
                f"# machine    : {platform.node()}  {platform.platform()}\n"
                f"# python     : {sys.version.split()[0]}\n"
                f"# work folder: {work}\n"
                f"# seeds      : {a.seeds}  (primary {a.primary_seed})\n{'#'*78}\n")

    seeds = [str(s) for s in a.seeds]
    stages = [
        ("check",             [PY, "hpc_run.py", "--stage", "check"]),
        ("smoke",             [PY, "hpc_run.py", "--stage", "smoke"]),
        ("full-study-seeds",  [PY, "hpc_run.py", "--stage", "full-study-seeds", "--seeds"] + seeds
                              + ["--primary-seed", str(a.primary_seed)]),
        ("derived",           [PY, "hpc_run.py", "--stage", "derived",
                               "--primary-seed", str(a.primary_seed)]),
        ("robustness",        [PY, "hpc_run.py", "--stage", "robustness",
                               "--n-schedules", str(a.n_schedules),
                               "--primary-seed", str(a.primary_seed)]),
        ("seed-compare",      [PY, "seed_compare.py", "--work", work, "--seeds"] + seeds),
        ("numbers",           [PY, "hpc_run.py", "--stage", "numbers",
                               "--primary-seed", str(a.primary_seed)]),
        ("latex-data",        [PY, "export_latex_data.py", "--results",
                               os.path.join(work, f"seed{a.primary_seed}"),
                               "--out", os.path.join(work, "paper_pack", "latex_data")]),
        ("paper-pack",        [PY, "paper_pack.py", "--work", work,
                               "--primary-seed", str(a.primary_seed), "--seeds"] + seeds),
        ("collect",           [PY, "collect_results.py", "--work", work]),
    ]
    failed = []
    for label, cmd in stages:
        if label in a.skip:
            print(f"[skip] {label}"); continue
        rc = run(cmd, log, manifest, label)
        if rc != 0:
            failed.append(label)
            if label in ("check", "full-study-seeds"):
                print(f"\n*** {label} failed - stopping. See {log} ***")
                break
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n{'#'*78}\n# RUN FINISHED {ts()}   failed stages: {failed or 'none'}\n{'#'*78}\n")
    print("\n" + "=" * 70)
    print(" finished stages :", [l for l, _ in stages if l not in failed and l not in a.skip])
    print(" failed stages   :", failed or "none")
    print(" log             :", log)
    print(" manifest        :", manifest)
    print(" carry back      :", os.path.join(os.path.dirname(work), "hpc_results.zip"))
    print("=" * 70)


if __name__ == "__main__":
    main()
