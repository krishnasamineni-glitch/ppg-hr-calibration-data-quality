"""Logs the SHA-256 of every Study E protocol file and compares it with FREEZE_MANIFEST_E.txt. A mismatch is logged
as a protocol change; the run continues so that the change is documented, not hidden."""
import os, sys
import confirm_common as CC
here = os.path.dirname(os.path.abspath(__file__))
FILES = ["PREREGISTRATION_E.md", "e_common.py", "run_E.py", "analyze_E.py",
         "confirm_common.py", "run_resnet.py", "run_beliefppg.py"]
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--write":
        with open(os.path.join(here, "FREEZE_MANIFEST_E.txt"), "w", encoding="utf-8") as f:
            f.write(f"# SHA-256 of the Study E protocol files at freezing, {sys.argv[2]}\n")
            for fn in FILES:
                f.write(f"{CC.file_sha256(os.path.join(here, fn))}  {fn}\n")
        sys.exit(0)
    man = os.path.join(here, "FREEZE_MANIFEST_E.txt")
    ref = dict(l.strip().split("  ", 1)[::-1] for l in open(man, encoding="utf-8") if l.strip() and not l.startswith("#"))
    logp = sys.argv[1] if len(sys.argv) > 1 else None
    bad = 0
    for fn in FILES:
        h = CC.file_sha256(os.path.join(here, fn)); ok = ref.get(fn) == h; bad += not ok
        CC.log(f"freeze {'OK      ' if ok else 'CHANGED '} {fn} {h[:16]}", logp)
    CC.log("Study E protocol files identical to the frozen version" if not bad else
           f"WARNING: {bad} protocol file(s) differ from the frozen version - record this in DEVIATIONS_E.md", logp)
