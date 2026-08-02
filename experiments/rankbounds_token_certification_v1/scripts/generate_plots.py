from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    work_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(work_dir / "src"))
    from plot_artifacts import generate_plots

    paths = generate_plots(args.run_dir)
    print(f"generated {len(paths)} SVG plots under {Path(args.run_dir).resolve() / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
