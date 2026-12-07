"""Train and replay E1 clock/schedule designs and the E3 matched gate interventions."""
from v5_experiment_io import run_cli
from v5_synthetic import synthetic_worker, synthetic_report


def configure(parser):
    parser.add_argument('--extended-e3',action='store_true',
                        help='Also train without gate L1 and intervene on selector scores.')


if __name__ == '__main__':
    run_cli('e1_e3', lambda args: synthetic_worker(args,'E1'), configure=configure, report=synthetic_report)
