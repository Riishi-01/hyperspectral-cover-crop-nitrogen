"""Command-line entry point for the cover-crop nitrogen benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ccn.artifacts import fit_final_artifacts
from ccn.config import ConfigError, load_config
from ccn.data import DataValidationError, prepare_data
from ccn.evaluation import run_primary, run_robustness, run_smoke
from ccn.figures import make_all_figures
from ccn.results import build_results

LOGGER = logging.getLogger("ccn")


def configure_logging(log_file: Path | None, verbose: bool) -> None:
    """Send concise progress to stderr and detailed progress to a log file."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccn",
        description="Cover-crop nitrogen and biomass prediction from EMIT and PRISMA spectra.",
    )
    parser.add_argument(
        "--config", default="configs/benchmark.toml", help="Path to the benchmark TOML file"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Show debug messages on the console"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "prepare", help="Download, verify and audit raw files; write the sample manifest"
    )

    evaluate = commands.add_parser("evaluate", help="Run nested grouped cross-validation")
    evaluate.add_argument("--jobs", type=int, default=1, help="Parallel outer folds (default: 1)")
    evaluate.add_argument(
        "--smoke", action="store_true", help="Tiny run: 3 folds, PRISMA nitrogen, no full benchmark"
    )
    evaluate.add_argument(
        "--robustness", action="store_true", help="Also run smoothed and continuum-removed checks"
    )
    evaluate.add_argument(
        "--force", action="store_true", help="Recompute checkpoints even when they are current"
    )

    commands.add_parser(
        "report", help="Build result tables, fact_pack.json and figures from checkpoints"
    )

    final = commands.add_parser(
        "fit-final", help="Refit final models on all labelled rows and save artifacts"
    )
    final.add_argument("--jobs", type=int, default=1, help="Parallel artifact fits (default: 1)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(None, args.verbose)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        LOGGER.error("%s", exc)
        return 2
    configure_logging(cfg.log_file, args.verbose)
    LOGGER.info("Command '%s' | config %s", args.command, cfg.config_path)

    if getattr(args, "jobs", 1) < 1:
        LOGGER.error("--jobs must be at least 1")
        return 2
    if getattr(args, "smoke", False) and getattr(args, "robustness", False):
        LOGGER.error("--smoke and --robustness cannot be combined")
        return 2

    try:
        if args.command == "prepare":
            prepare_data(cfg)
        elif args.command == "evaluate":
            if args.smoke:
                run_smoke(cfg, n_jobs=args.jobs, force=args.force)
            else:
                run_primary(cfg, n_jobs=args.jobs, force=args.force)
                if args.robustness:
                    run_robustness(cfg, n_jobs=args.jobs, force=args.force)
        elif args.command == "report":
            build_results(cfg)
            make_all_figures(cfg)
        elif args.command == "fit-final":
            fit_final_artifacts(cfg, n_jobs=args.jobs)
        else:
            LOGGER.error("Unknown command: %s", args.command)
            return 2
    except (ConfigError, DataValidationError) as exc:
        LOGGER.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted")
        return 130

    LOGGER.info("Command '%s' finished", args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
