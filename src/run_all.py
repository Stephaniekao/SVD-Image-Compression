"""Run every script in order, so every number and figure in the report is regenerated.

Run:  python src/run_all.py
Stops at the first script that fails.
"""
import subprocess
import sys

from config import DATA_PATH, ROOT

SCRIPTS = [
    ["test_methods.py"],
    ["simulate.py"],
    ["small_example.py"],
    ["check_simulation.py"],
    ["image_analysis.py", str(DATA_PATH)],
    ["run_real.py"],
    ["check_assumptions.py"],
    ["baseline.py"],
    ["probability.py"],
    ["demo.py", "--k", "2", "5", "20", "50", "100"],
]


def main():
    for script, *args in SCRIPTS:
        print(f"\n########## {script} ##########", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / script), *args], check=True)
    print("\nAll scripts finished without errors.")


if __name__ == "__main__":
    main()
