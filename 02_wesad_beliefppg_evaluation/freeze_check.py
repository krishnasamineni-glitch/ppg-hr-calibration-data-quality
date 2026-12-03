"""Logs the SHA-256 of every protocol file and compares it with FREEZE_MANIFEST.txt (written when the protocol was
frozen). A mismatch is logged as a protocol change; the run continues so that the change is documented, not hidden."""
import os, sys, glob
import confirm_common as CC
here = os.path.dirname(os.path.abspath(__file__))
files = ["PREREGISTRATION.md", "confirm_common.py", "prep_data.py", "run_resnet.py", "run_beliefppg.py", "analyze.py"]
man = os.path.join(here, "FREEZE_MANIFEST.txt")
ref = dict(l.strip().split("  ", 1)[::-1] for l in open(man, encoding="utf-8") if l.strip() and not l.startswith("#"))
logp = sys.argv[1] if len(sys.argv) > 1 else None
bad = 0
for f in files:
    h = CC.file_sha256(os.path.join(here, f))
    ok = ref.get(f) == h
    bad += not ok
    CC.log(f"freeze {'OK      ' if ok else 'CHANGED '} {f} {h[:16]}", logp)
CC.log("protocol files identical to the frozen version" if not bad else f"WARNING: {bad} protocol file(s) differ from the frozen version - record this in DEVIATIONS.md", logp)
