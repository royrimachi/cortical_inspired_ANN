"""CLI: extract | build_mnist_cache | verify"""

from __future__ import annotations

import argparse
from pathlib import Path

from cortical_v2_prep.config import load_config
from cortical_v2_prep.extract import run_extract
from cortical_v2_prep.mnist_cache import (
    run_build_mnist_cache,
    run_build_mnist_caches,
    run_build_sequence_cache,
    run_build_sequence_caches,
)
from cortical_v2_prep.build_random_matched import run_build_random_matched
from cortical_v2_prep.verify import run_verify
from cortical_v2_prep.visualize_random_matched import run_visualize_random_matched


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

    p_cache = sub.add_parser(
        "build_mnist_cache",
        help="Download dataset and build p-sequence cache (MNIST or Fashion-MNIST)",
    )
    p_cache.add_argument(
        "--dataset",
        choices=("mnist", "fashion_mnist"),
        default="mnist",
        help="Sequence dataset (default: mnist)",
    )
    p_cache.add_argument(
        "--reuse-perm",
        type=Path,
        default=None,
        help="Path to perm_784.pt to reuse (required for fashion_mnist)",
    )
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

    p_rand = sub.add_parser(
        "build_random_matched",
        help="Random within-block masks + shuffled w_bio from reference (matched nnz/B)",
    )
    p_rand.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Reference artifacts dir (default: artifacts/H512_within_fixedk_pure)",
    )
    p_rand.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output artifacts dir (default: artifacts/H512_within_fixedk_random_matched)",
    )
    p_rand.add_argument("--mask-seed", type=int, default=4242)
    p_rand.add_argument("--w-shuffle-seed", type=int, default=4343)

    p_viz = sub.add_parser(
        "visualize_random_matched",
        help="Plot brain vs random-matched artifact comparison into output/plots/",
    )
    p_viz.add_argument("--reference", type=Path, default=None)
    p_viz.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "extract":
        run_extract(cfg)
    elif args.command == "build_mnist_cache":
        dataset = str(args.dataset)
        reuse_perm = args.reuse_perm
        if dataset == "fashion_mnist":
            if reuse_perm is None:
                parser.error(
                    "fashion_mnist requires --reuse-perm pointing to canonical perm_784.pt"
                )
            if not Path(reuse_perm).expanduser().is_file():
                parser.error(f"--reuse-perm file not found: {reuse_perm}")
        if args.all_chunks:
            run_build_sequence_caches(
                cfg, [16, 28], dataset=dataset, reuse_perm=reuse_perm
            )
        elif args.pixels_per_step:
            ps = args.pixels_per_step
            if len(ps) == 1:
                run_build_sequence_cache(
                    cfg,
                    dataset=dataset,
                    pixels_per_step=ps[0],
                    reuse_perm=reuse_perm,
                )
            else:
                run_build_sequence_caches(
                    cfg, ps, dataset=dataset, reuse_perm=reuse_perm
                )
        else:
            run_build_sequence_cache(
                cfg, dataset=dataset, pixels_per_step=None, reuse_perm=reuse_perm
            )
    elif args.command == "verify":
        run_verify(cfg)
    elif args.command == "build_random_matched":
        from cortical_v2_prep.config import _PKG_ROOT

        ref = args.reference or (_PKG_ROOT / "artifacts" / "H512_within_fixedk_pure")
        out = args.output or (_PKG_ROOT / "artifacts" / "H512_within_fixedk_random_matched")
        run_build_random_matched(
            ref,
            out,
            mask_seed=args.mask_seed,
            w_shuffle_seed=args.w_shuffle_seed,
        )
    elif args.command == "visualize_random_matched":
        from cortical_v2_prep.config import _PKG_ROOT

        ref = args.reference or (_PKG_ROOT / "artifacts" / "H512_within_fixedk_pure")
        out = args.output or (_PKG_ROOT / "artifacts" / "H512_within_fixedk_random_matched")
        run_visualize_random_matched(ref, out)
    else:
        parser.error(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
