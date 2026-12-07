"""List the runs a reset interrupted, with the latest saved state of each.

    python3 scripts/after_reset.py [--exchange-directory DIR]

A run launched again on its existing output directory resumes from the latest save.
"""

import argparse
import os
import sys
import types
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "solver_experiments"
sys.modules["solver_experiments"] = types.ModuleType("solver_experiments")
sys.modules["solver_experiments"].__path__ = [str(PACKAGE)]

from solver_experiments import registry  # noqa: E402


def latest_save(data_path: str | None) -> Path | None:
    if not data_path:
        return None
    saves = sorted(
        Path(data_path).rglob("state_*.npz"), key=lambda p: p.stat().st_mtime
    )
    return saves[-1] if saves else None


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--exchange-directory", type=Path, default=os.environ.get("THM_EXCHANGE_DIR")
    )
    options = parser.parse_args(arguments)
    if options.exchange_directory is None:
        print("set THM_EXCHANGE_DIR or give --exchange-directory", file=sys.stderr)
        return 78
    latest = registry.latest_by_run(
        registry.read_all_events(options.exchange_directory)
    )
    for run, event in sorted(latest.items()):
        if event.get("status") == registry.INTERRUPTED:
            print(
                f"{run}\t{event.get('container')}\t{event.get('data_path')}\t"
                f"{latest_save(event.get('data_path'))}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
