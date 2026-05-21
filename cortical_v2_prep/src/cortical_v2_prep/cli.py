"""CLI: extract | build_mnist_cache | verify"""

from __future__ import annotations

import argparse
from pathlib import Path

from cortical_v2_prep.config import load_config
from cortical_v2_prep.extract import run_extract
from cortical_v2_prep.mnist_cache import run_build_mnist_cache, run_build_mnist_caches
from cortical_v2_prep.verify import run_verify


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cortical-v2-prep")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (default: configs/default.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("extract", help="Extract topology + W_bio from blueprint CSV")

    p_cache = sub.add_parser("build_mnist_cache", help="Download MNIST and build p-MNIST cache")
    p_cache.add_argument(
        "--pixels-per-step",
        type=int,
        nargs="*",
        default=None,
        help="One or more chunk sizes (e.g. 16 28); default from config",
    )
    p_cache.add_argument(
        "--all-chunks",
        action="store_true",
        help="Build recommended caches: p=16 and p=28",
    )

    sub.add_parser("verify", help="Run all verification checks and write REVIEW.md")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "extract":
        run_extract(cfg)
    elif args.command == "build_mnist_cache":
        if args.all_chunks:
            run_build_mnist_caches(cfg, [16, 28])
        elif args.pixels_per_step:
            ps = args.pixels_per_step
            if len(ps) == 1:
                run_build_mnist_cache(cfg, pixels_per_step=ps[0])
            else:
                run_build_mnist_caches(cfg, ps)
        else:
            run_build_mnist_cache(cfg, pixels_per_step=None)
    elif args.command == "verify":
        run_verify(cfg)
    else:
        parser.error(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
