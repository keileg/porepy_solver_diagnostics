"""Print the project's disk use by container, and the largest items under each root.

python3 scripts/disk_report.py [--host-directory DIR] [--project thm] [--top 5]
"""

import argparse
import json
import sys
import types
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "solver_experiments"
sys.modules["solver_experiments"] = types.ModuleType("solver_experiments")
sys.modules["solver_experiments"].__path__ = [str(PACKAGE)]

from solver_experiments import disk  # noqa: E402
from solver_experiments.leases import Host  # noqa: E402

GB = 1024**3


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host-directory", type=Path)
    parser.add_argument("--project", default="thm")
    parser.add_argument("--top", type=int, default=5)
    options = parser.parse_args(arguments)
    host = Host() if options.host_directory is None else Host(options.host_directory)
    for path in sorted((host.directory / "usage").glob(f"{options.project}.*.json")):
        report = json.loads(path.read_text())
        print(
            f"{report['container']}: {report['total_bytes'] / GB:.1f} GB "
            f"at {report['timestamp']}"
        )
        for root in report["roots"]:
            largest = sorted(
                ((disk.tree_bytes(item), item) for item in Path(root).glob("*")),
                reverse=True,
            )[: options.top]
            for size, item in largest:
                print(f"    {size / GB:8.2f} GB  {item}")
    print(f"project total: {disk.project_bytes(host, options.project) / GB:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
