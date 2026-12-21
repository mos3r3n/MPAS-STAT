"""Command-line entry point for the EFSO figures."""

import argparse

from ..efso.plot import load_config, run_plots


def main() -> None:
    """Command ``mpas-stat-efso-plot``: figures of observation impact over many cycles (§7)."""
    parser = argparse.ArgumentParser(description="Plot observation impacts written by mpas-stat-efso")
    parser.add_argument("-c", "--config", required=True, help="YAML configuration file")
    run_plots(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
