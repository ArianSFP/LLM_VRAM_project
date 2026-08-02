"""Non-scientific path-containment probes for PowerShell stage wrappers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def _resolved_directory(value: str, *, name: str) -> Path:
    path = Path(value).resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"{name} is not a directory: {path}")
    return path


def _relative_component(value: str) -> Path:
    component = Path(value)
    if component.is_absolute() or not component.parts:
        raise ValueError(f"required directory must be relative: {value!r}")
    if any(part in {"", ".", ".."} for part in component.parts):
        raise ValueError(f"unsafe required directory component: {value!r}")
    return component


def _containment(arguments: argparse.Namespace) -> int:
    work_dir = _resolved_directory(arguments.work_dir, name="WORK_DIR")
    temp_dir = _resolved_directory(arguments.temp_dir, name="stage temporary directory")
    if temp_dir != work_dir and work_dir not in temp_dir.parents:
        raise ValueError("stage temporary directory escaped WORK_DIR")
    return 0


def _bootstrap(arguments: argparse.Namespace) -> int:
    work_dir = _resolved_directory(arguments.work_dir, name="WORK_DIR")
    required = tuple(_relative_component(value) for value in arguments.required_directory)
    if not required:
        raise ValueError("bootstrap requires at least one declared directory")
    missing = [str(value) for value in required if not (work_dir / value).is_dir()]
    if missing:
        raise ValueError("missing WORK_DIR directories: " + ", ".join(missing))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    containment = subparsers.add_parser("containment")
    containment.add_argument("--work-dir", required=True)
    containment.add_argument("--temp-dir", required=True)
    containment.set_defaults(handler=_containment)

    bootstrap = subparsers.add_parser("bootstrap")
    bootstrap.add_argument("--work-dir", required=True)
    bootstrap.add_argument("--required-directory", action="append", required=True)
    bootstrap.set_defaults(handler=_bootstrap)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
