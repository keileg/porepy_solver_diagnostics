"""Start ``solver_experiments.launch`` without importing the package's heavy modules.

The launcher needs only the standard library. The package's ``__init__`` imports PorePy,
which the launcher's own process neither needs nor should hold in memory beside the run.
"""

import sys
import types
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "solver_experiments"
stub = types.ModuleType("solver_experiments")
stub.__path__ = [str(PACKAGE)]
sys.modules["solver_experiments"] = stub

from solver_experiments.launch import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
