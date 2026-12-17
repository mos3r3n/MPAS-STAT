"""Command-line entry point for EFSO."""

import argparse

from ..efso.config import EfsoConfig
from ..efso.driver import run_efso


def main() -> None:
    """Command ``mpas-stat-efso``: impact of every observation on the forecast error (§7)."""
    parser = argparse.ArgumentParser(
        description="Ensemble forecast sensitivity to observations (EFSO) for an LETKF. "
                    "Runs on one node with n_processes, or on several with mpiexec.")
    parser.add_argument("config", nargs="?", help="YAML configuration file")
    parser.add_argument("-c", "--config", dest="config_opt", metavar="CONFIG",
                        help="YAML configuration file (same as the positional argument)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output files if they exist (overrides config)")
    args = parser.parse_args()
    path = args.config_opt or args.config
    if not path:
        parser.error("a configuration file is required (-c CONFIG)")
    config = EfsoConfig.from_yaml(path)
    if args.overwrite:
        config.overwrite = True
    run_efso(config)


if __name__ == "__main__":
    main()
