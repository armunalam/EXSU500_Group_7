"""Run the whole pipeline, steps 01 to 07, and build results/report.html.

Each step runs in order and the run stops at the first failure.

Usage:
    python run_all.py                  # everything (the download skips files already in data/raw)
    python run_all.py --skip-download  # start from the existing data/raw files
    python run_all.py --n-boot 200     # fewer bootstrap resamples, for a quick check
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01_download_data.py", "Download the clinical tables from TCIA"),
    ("02_clean.py", "Clean each cohort"),
    ("03_harmonise.py", "Harmonise the cohorts and choose predictors"),
    ("04_make_splits.py", "Declare the evaluation splits"),
    ("05_train_evaluate.py", "Train, tune and evaluate the models"),
    ("06_report.py", "Build the tables and figures"),
    ("07_html_report.py", "Write the HTML report"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-download", action="store_true", help="do not run step 01")
    parser.add_argument("--n-boot", type=int, help="bootstrap resamples for step 05 (default in src/config.py)")
    args = parser.parse_args()

    steps = [s for s in STEPS if not (args.skip_download and s[0].startswith("01_"))]
    start = time.time()
    for i, (script, description) in enumerate(steps, 1):
        cmd = [sys.executable, str(ROOT / "src" / script)]
        if script.startswith("05_") and args.n_boot:
            cmd += ["--n-boot", str(args.n_boot)]
        print(f"\n[{i}/{len(steps)}] {description} ({script})", flush=True)
        t0 = time.time()
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStep {script} failed with exit code {result.returncode}. Stopping.")
        print(f"      done in {time.time() - t0:.0f} s", flush=True)

    print(f"\nAll steps finished in {time.time() - start:.0f} s.")
    print(f"Report: {ROOT / 'results' / 'report.html'}")


if __name__ == "__main__":
    main()
