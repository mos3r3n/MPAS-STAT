"""Command-line entry point for preemptive ensemble forecasts."""

import argparse

from ..preempt.config import PreemptConfig
from ..preempt.driver import run_preempt


def main() -> None:
    """Command ``mpas-stat-preempt``: update an ensemble forecast with later observations (§7)."""
    parser = argparse.ArgumentParser(
        description="Update an existing ensemble forecast with observations that arrived after it "
                    "started, using ensemble-DA HofX and no model run. Writes MPAS files for "
                    "mpas-stat-model.")
    parser.add_argument("config", nargs="?", help="YAML configuration file")
    parser.add_argument("-c", "--config", dest="config_opt", metavar="CONFIG",
                        help="YAML configuration file (same as the positional argument)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output files if they exist (overrides config)")
    args = parser.parse_args()
    path = args.config_opt or args.config
    if not path:
        parser.error("a configuration file is required (-c CONFIG)")
    config = PreemptConfig.from_yaml(path)
    if args.overwrite:
        config.overwrite = True
    run_preempt(config)


if __name__ == "__main__":
    main()
