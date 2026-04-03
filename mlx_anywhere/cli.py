"""Command-line interface for mlx-anywhere."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="mlx-anywhere",
        description="Convert HuggingFace models to MLX quantized format on any hardware.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # convert subcommand
    p = sub.add_parser("convert", help="Convert and quantize a model")
    p.add_argument("--hf-path",     required=True, help="HF model ID or local path")
    p.add_argument("--mlx-path",    required=True, help="Output directory")
    p.add_argument("--bits",        type=int, default=4, choices=[4, 8], help="Quantization bits (default: 4)")
    p.add_argument("--group-size",  type=int, default=64, choices=[32, 64, 128], help="Group size (default: 64)")
    p.add_argument("--upload-repo", default=None, help="HuggingFace repo to upload result to")

    args = parser.parse_args()

    if args.command == "convert":
        from .convert import convert
        convert(
            hf_path=args.hf_path,
            mlx_path=args.mlx_path,
            bits=args.bits,
            group_size=args.group_size,
            upload_repo=args.upload_repo,
        )


if __name__ == "__main__":
    main()
