from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

STEPS = [
    "01_prepare_inputs.py",
    "02_demand_generator.py",
    "03_state.py",
    "04_queue_network.py",
    "05_mpc_optimizer.py",
    "06_qubo_solver.py",
    "07_robustness.py",
    "08_bottleneck_analysis.py",
    "generate_article_figures.py",
]


def main() -> None:
    for script in STEPS:
        path = ROOT / script
        print(f"\n=== Running {script} ===", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
