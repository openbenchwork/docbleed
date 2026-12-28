"""Command-line interface for docbleed."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .specs import COVERAGE_FAMILIES, EXTRA, GENERIC


def _cmd_version(_args: argparse.Namespace) -> int:
    print(__version__)
    return 0


def _cmd_families(args: argparse.Namespace) -> int:
    if args.json:
        print(
            json.dumps(
                {"families": list(COVERAGE_FAMILIES), "generic": GENERIC, "extra": EXTRA},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print("\n".join(COVERAGE_FAMILIES))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .probes import run_case
    from .specs import build_model

    try:
        model = build_model(
            args.family,
            num_layers=args.layers,
            vocab_size=args.vocab_size,
            model_seed=args.model_seed,
        )
        case = {
            "id": f"cli-{args.family}",
            "family": args.family,
            "seed": args.seed,
            "vocab_size": args.vocab_size,
            "lengths": [args.first_len, args.second_len],
            "mode": args.mode,
            "use_cache": args.use_cache,
        }
        result = run_case(model, case)
    except Exception as exc:  # noqa: BLE001
        print(f"docbleed: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["verdict"] == "UNKNOWN":
        return 2
    if args.fail_on_leak and result["verdict"] == "LEAK":
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docbleed",
        description=(
            "Probe tiny random-init causal LMs for cross-document leakage across "
            "packed/padded batch boundaries."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="print package version")
    p_version.set_defaults(func=_cmd_version)

    p_families = sub.add_parser("families", help="list supported config families")
    p_families.add_argument("--json", action="store_true")
    p_families.set_defaults(func=_cmd_families)

    p_check = sub.add_parser("check", help="run a boundary leakage probe (needs probe extras)")
    p_check.add_argument("--family", default="llama")
    p_check.add_argument("--release-note", default="current environment")
    p_check.add_argument("--mode", default="packed_no_boundary")
    p_check.add_argument("--seed", type=int, default=1)
    p_check.add_argument("--model-seed", type=int, default=0)
    p_check.add_argument("--layers", type=int, default=2)
    p_check.add_argument("--vocab-size", type=int, default=64)
    p_check.add_argument("--first-len", type=int, default=8)
    p_check.add_argument("--second-len", type=int, default=6)
    p_check.add_argument("--use-cache", action="store_true")
    p_check.add_argument("--fail-on-leak", action="store_true")
    p_check.set_defaults(func=_cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
