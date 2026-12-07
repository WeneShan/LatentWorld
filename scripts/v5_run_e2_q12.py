"""Run Q=12 overlapping-support forecasts, shortcut audits and particle-budget curves."""
from v5_experiment_io import run_cli
from v5_synthetic import synthetic_worker, synthetic_report


if __name__ == '__main__':
    run_cli('e2_q12', lambda args: synthetic_worker(args,'E2'), report=synthetic_report)
