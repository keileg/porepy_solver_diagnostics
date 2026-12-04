"""One point of the clean long-temperature sweep, with one solver setting changed.

    python run_point.py <label> <injection_temperature> [key=value ...]

Values are parsed as Python literals where possible (`linear_backend=pypardiso`,
`cap_to_bounds=False`). Output goes to `results/a2/clean/<label>`.
"""

import ast
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, "/workdir/solver_experiments/scripts")
from run_sweep import LONG_RUN, SWEEPS, WELLS_AT_FRACTURES  # noqa: E402

from solver_experiments import CaseSpec, run_case  # noqa: E402


def literal(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


label, temperature = sys.argv[1], float(sys.argv[2])
changes = dict(arg.split("=", 1) for arg in sys.argv[3:])
solver = SWEEPS["clean_long_temperature"][0]
solver = replace(solver, **{k: literal(v) for k, v in changes.items()})
case = CaseSpec(**LONG_RUN, **WELLS_AT_FRACTURES, injection_temperature=temperature)
out = Path("/workdir/solver_experiments/results/a2/clean") / label
out.mkdir(parents=True, exist_ok=True)
(out / "env.txt").write_text(
    repr({k: v for k, v in os.environ.items() if "THREAD" in k})
)
os.chdir(out)
logging.basicConfig(
    filename=out / "run.log",
    level=logging.INFO,
    force=True,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
run_case(case, solver, out)
