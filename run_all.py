"""Run the paper's replication scripts sequentially using local authorized inputs."""
from pathlib import Path
import argparse
import csv
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["models/gpu_credit_engine.py", "--out", "results/enhanced", "--paths", "40000", "--seed", "431"],
    ["models/gpu_credit_extension.py"],
    ["market_calibration/calibrate.py"],
    ["market_calibration/integrate_gpu.py"],
    ["historical_analysis/historical.py"],
    ["historical_analysis/gpu_history.py"],
    ["historical_analysis/figures.py"],
    ["refined_analysis/refine.py"],
    ["refined_analysis/operating.py"],
    ["refined_analysis/figures_refined.py"],
    ["referee_audit.py"],
    ["referee_extra.py"],
    ["refined_analysis/operating_scenarios.py"],
    ["referee_controlled.py"],
    ["referee_dependence.py"],
    ["referee_basis.py"],
    ["referee_followup.py"],
    ["followup_extra.py"],
    ["referee_round3.py"],
    ["referee_round3_figures.py"],
    ["referee_round3_tests.py"],
    ["referee_round4.py"],
    ["referee_round4_extra.py"],
    ["referee_round4_figures.py"],
    ["referee_round4_tests.py"],
    ["referee_round5.py"],
    ["referee_round5_figures.py"],
    ["referee_round5_tests.py"],
    ["referee_round6.py"],
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run:
        with (ROOT / "INPUT_SCHEMAS.csv").open(newline="", encoding="utf-8") as f:
            missing = [r["relative_path"] for r in csv.DictReader(f) if not (ROOT / r["relative_path"]).is_file()]
        if missing:
            raise SystemExit("Restore authorized inputs with restore_inputs.py first. Missing:\n" + "\n".join(missing))
    for step in STEPS:
        print("python " + " ".join(step), flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, *step], cwd=ROOT, check=True)

if __name__ == "__main__":
    main()
