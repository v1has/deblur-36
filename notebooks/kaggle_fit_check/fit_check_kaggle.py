"""DeBlur-36 step 5a: global-fit validation on Kaggle CPU (experiment-design.md 4.6.4-4.6.6).

Kaggle script kernel: CPU, internet on. Clones the repository at REF (set to the exact commit when
pushing), regenerates Val-ID / Val-OOD with the canonical BASIC layout and refuses to continue
unless their SHA-256 match configs/eval_checksums.json, rechecks two of the six grid-reference
rows computed locally before the host stopped that run, then runs the full protocol and writes
runs/fit_check/report.md. Output: /kaggle/working/fit_check_out.zip.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

REPO = "https://github.com/v1has/deblur-36.git"
REF = "main"     # replaced by the exact commit when the kernel is pushed
WORK = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path(".").resolve()
ROOT = WORK / "deblur-36"
T0 = time.time()


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


if not ROOT.exists():
    sh(f"git clone --quiet {REPO} {ROOT}")
sh(f"git -C {ROOT} checkout --quiet {REF} && git -C {ROOT} log --oneline -1")
sh(f"pip install --quiet -e {ROOT}")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sh("nproc; free -m; python -c \"import PIL, numpy, scipy, platform; "
   "print('pillow', PIL.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, platform.platform())\"")
sh("python -m deblur36 fetch-fonts")
sh("python -m deblur36 make-eval-sets --sets val_id val_ood")

import pandas as pd  # noqa: E402

from deblur36.config import load_config  # noqa: E402
from deblur36.experiments import fit_check, fit_report  # noqa: E402

cfg = load_config()
for s in ("val_id", "val_ood"):
    print(s, "canonical checksum OK:", fit_check.verify_canonical(cfg, s), flush=True)   # raises on mismatch
t_setup = time.time() - T0

# ---- cross-platform recheck of reused rows (design 4.6.6) ------------------------------------
read = dict(keep_default_na=False, na_values=[""], dtype={"text": str, "fit_deltas": str})
seed = pd.read_csv(ROOT / "results/step5a/seed_rows_windows.csv", **read)
out_dir = ROOT / "runs/fit_check"
out_dir.mkdir(parents=True, exist_ok=True)
seed.to_csv(out_dir / "seed_rows.csv", index=False)
keys = {("val_id", 1, "gridref_sighat"), ("val_id", 3, "gridref_sighat")}
t = time.time()
rc_path = fit_check.run(cfg, out="fit_check_recheck", conds=["gridref_sighat"], only=keys)
t_recheck = time.time() - t
shutil.copy(rc_path, out_dir / "recheck.csv")
rc = pd.read_csv(rc_path, **read)
j = rc.merge(seed, on=["set", "index", "cond"], suffixes=("_c", "_l"))
params = ["fit_font", "fit_stroke", "fit_size", "fit_tracking", "fit_phase", "fit_deltas", "fit_dx", "fit_baseline"]
same = (len(j) == 2 and all(str(r[f"{c}_c"]) == str(r[f"{c}_l"]) for _, r in j.iterrows() for c in params)
        and bool(((j.A_c - j.A_l).abs() < 1e-6).all()))
print("recheck:", j[["index"] + [f"{c}_{s}" for c in ("fit_font", "fit_size", "fit_tracking", "A") for s in "lc"]]
      .to_string(), "\ncompatible:", same, flush=True)
if same:
    seed["impl"] = fit_check.impl_hash()
    reuse = WORK / "seed_stamped.csv"
    seed.to_csv(reuse, index=False)
else:
    reuse = rc_path          # use the freshly computed cloud rows; the other 4 are recomputed

# ---- full protocol --------------------------------------------------------------------------
t = time.time()
fit_check.run(cfg, reuse=str(reuse))
t_main = time.time() - t
print(fit_report.report(cfg), flush=True)
sh("free -m")
(out_dir / "kaggle_timing.json").write_text(json.dumps(
    {"setup_s": t_setup, "recheck_s": t_recheck, "main_s": t_main, "total_s": time.time() - T0,
     "recheck_compatible": same, "ref": REF}, indent=2))
shutil.make_archive(str(WORK / "fit_check_out"), "zip", ROOT / "runs")
print("done", time.time() - T0, "s", flush=True)
