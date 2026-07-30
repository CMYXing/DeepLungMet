"""Command-line interface for end-to-end inference."""

from __future__ import annotations

import argparse

from DeepLungMet.paths import default_model_root
from DeepLungMet.pipeline import DeepLungMetPipeline, save_results


def build_parser():
    parser = argparse.ArgumentParser(
        prog="deeplungmet",
        description=(
            "Detect pulmonary nodules, reduce false positives, and classify "
            "each remaining candidate for lung metastasis."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", required=True, help="input chest CT volume")
    parser.add_argument(
        "--lung-mask",
        help="optional binary lung mask; omitted when --mask-mode is auto or none",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("auto", "provided", "none"),
        default="auto",
        help="automatic lung-region estimate, required external mask, or full CT",
    )
    parser.add_argument(
        "--models",
        default=str(default_model_root()),
        help="root containing detection and classification models",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, mps, cuda, or cuda:<index>",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="maximum PyTorch CPU threads",
    )
    parser.add_argument(
        "--patch-size",
        nargs=3,
        type=int,
        metavar=("X", "Y", "Z"),
        help="detector patch dimensions; each must be divisible by 16",
    )
    parser.add_argument(
        "--output",
        default="output/predictions.csv",
        help="output CSV path",
    )
    parser.add_argument("--quiet", action="store_true", help="hide patch progress")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mask_mode == "provided" and not args.lung_mask:
        parser.error("--lung-mask is required when --mask-mode=provided")

    pipeline = DeepLungMetPipeline(
        args.models,
        device=args.device,
        patch_size=args.patch_size,
        num_threads=args.threads,
    )
    print(f"Device: {pipeline.device}; CPU threads: {pipeline.num_threads}")
    results = pipeline.predict(
        args.image,
        lung_mask=args.lung_mask,
        mask_mode=args.mask_mode,
        verbose=not args.quiet,
    )
    output = save_results(results, args.output)
    print(f"Saved {len(results)} predictions to {output}")


if __name__ == "__main__":
    main()
