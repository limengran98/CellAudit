"""Unified command-line interface for CellDFR."""

from __future__ import annotations

import argparse
import sys

COMMANDS = {
    "demo": "fit a correction on synthetic CPU data and compare the two models",
    "compare": "measure the change in input contribution with paired replacements",
    "validate": "check the initial program and report available BBBC profiles",
    "scores": "verify archived score summaries or analyze supplied scores (standard library)",
    "cellscientist": "search, train, correct, and evaluate cellular response models",
    "cellaudit": "inspect controlled search settings and run fixed-model audits",
}


def main(argv: list[str] | None = None) -> int:
    """Load only the dependencies of the selected component."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        parser = argparse.ArgumentParser(
            prog="celldfr",
            description="CellDFR | Discover, Falsify, Revise",
            epilog="Start with celldfr demo --output outputs/demo. Use COMMAND --help for options.",
        )
        commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
        for name, description in COMMANDS.items():
            commands.add_parser(name, help=description, add_help=False)
        if not args:
            parser.print_help()
            return 0
        parser.parse_args(args)
        return 0

    command, *rest = args
    if command == "scores":
        from cellaudit.revision import main as scores
        scores(rest)
        return 0
    if command in {"cellaudit", "compare"}:
        from cellaudit.cli import main as audit
        return audit(rest if command == "cellaudit" else args)

    from cellscientist.cli import main as develop
    return develop(rest if command == "cellscientist" else args)
