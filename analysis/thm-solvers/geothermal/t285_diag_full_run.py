"""A full clean long-temperature run with the fluid enthalpy measured from `h_ref`.

    campaign_env.sh python full_run.py <label> <injection_temperature> <h_ref> [key=value]

`h_ref` is a temperature [K] or `fracture_mean` (see `probe.shift_enthalpy_reference`).

Like `results/a2/clean/run_point.py` (key=value pairs are SolverSpec fields), plus the
enthalpy reference shift of `probe.py`: the fluid's specific enthalpy is c (T - h_ref),
every other use of the reference temperature unchanged. Output in
`results/a2/clean/<label>`.
"""

import ast
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, "/workdir/solver_experiments/scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver_experiments.runner as runner  # noqa: E402
from probe import shift_enthalpy_reference  # noqa: E402
from run_sweep import LONG_RUN, SWEEPS, WELLS_AT_FRACTURES  # noqa: E402

from solver_experiments import CaseSpec, run_case  # noqa: E402


def literal(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


label, temperature, h_ref = sys.argv[1], float(sys.argv[2]), literal(sys.argv[3])
changes = dict(arg.split("=", 1) for arg in sys.argv[4:])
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

build_model = runner.build_model


built = []


def build_with_shifted_enthalpy(*args, **kwargs):
    model = build_model(*args, **kwargs)
    shift_enthalpy_reference(model, h_ref)
    built.append(model)
    return model


runner.build_model = build_with_shifted_enthalpy
try:
    run_case(case, solver, out)
finally:
    history = getattr(built[0], "enthalpy_reference_history", []) if built else []
    (out / "enthalpy_reference.json").write_text(json.dumps(history))
