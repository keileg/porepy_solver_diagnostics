"""Run the reproduction fingerprints of a named code state and compare them.

Usage:
    python3 scripts/check_fingerprints.py [--record] [--only NAME] [STATE ...]

Each fingerprint is a short run whose telemetry must reproduce the stored reference
record for record, apart from wall-clock times and grid ids (spec 4.4). It lives in
``fingerprints/<state>/<name>/`` as ``fingerprint.toml`` and ``reference.jsonl.gz``. The
toml holds the command (``{output}`` stands for the run's output directory and
``{fingerprint}`` for this directory) and the glob of the telemetry file the run writes.
With no state given, every state in ``code_states.toml`` is checked.

Fingerprints compare only within one environment: the check stops if the PETSc build
or a package version differs from the one the state was checked with, or if a checkout
is not the state's (by tree id). ``campaign_env.sh`` takes PorePy from
``POREPY_WORKTREE`` and defaults to a checkout that is not the ``coso-dt`` tree, so
point it at the ``coso-dt`` checkout; otherwise the check exits 2. ``--record`` writes
the reference from the run instead of comparing, for a core change that alters a
fingerprint on purpose; the commit message then says why.

Exit status: 0 all pass, 1 a fingerprint differs, 2 the environment or code state does
not match.

"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Iterator

HARNESS = Path(__file__).resolve().parents[1]
WALL_CLOCK = {"solve_time"}
GRID_LABEL = {"domain_id", "subdomain_ids", "interface_id"}
KEYED_BY_GRID = "by_subdomain"
MISSING = object()


class FingerprintRunFailed(Exception):
    """The fingerprint's run did not produce its telemetry."""


def leaves(record: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """The values of a record by path, without wall-clock times and grid ids.

    A ``by_subdomain`` dictionary is keyed by grid ids, which differ between runs. Its
    entries are compared in the order of the ids, which follows the grids' creation.

    """
    if isinstance(record, dict):
        for key, value in record.items():
            if key in WALL_CLOCK or key in GRID_LABEL:
                continue
            if key == KEYED_BY_GRID and isinstance(value, dict):
                ordered = [value[k] for k in sorted(value, key=int)]
                yield from leaves(ordered, f"{path}/{key}")
            else:
                yield from leaves(value, f"{path}/{key}")
    elif isinstance(record, list):
        for index, value in enumerate(record):
            yield from leaves(value, f"{path}[{index}]")
    else:
        yield path, record


def first_difference(
    reference: list[dict], result: list[dict]
) -> tuple[int, str, Any, Any] | None:
    """The first record, path and values where two telemetry lists differ, or None."""
    for index, (expected, actual) in enumerate(zip(reference, result)):
        left, right = dict(leaves(expected)), dict(leaves(actual))
        for path in sorted(left.keys() | right.keys()):
            expected, actual = left.get(path, MISSING), right.get(path, MISSING)
            if expected != actual:
                return index, path, show(expected), show(actual)
    if len(reference) != len(result):
        return (
            min(len(reference), len(result)),
            "<number of records>",
            (len(reference)),
            len(result),
        )
    return None


def show(value: Any) -> Any:
    return "<missing>" if value is MISSING else value


def read_records(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def tree_of(repository: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD^{tree}"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def package_versions(names: list[str]) -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def petscvariables_sha256() -> str | None:
    import hashlib
    import importlib.util

    spec = importlib.util.find_spec("petsc4py")
    if spec is None or spec.origin is None:
        return None
    path = Path(spec.origin).resolve().parents[1] / "petsc" / "conf" / "petscvariables"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def mismatches_with_state(state: dict, checkouts: dict[str, Path]) -> list[str]:
    """What differs between the state and this machine: the PETSc build, the trees."""
    problems = []
    if petscvariables_sha256() != state["environment"]["petscvariables_sha256"]:
        problems.append("the PETSc build differs from the one the state was checked in")
    expected = state["environment"].get("packages", {})
    actual = package_versions([name for name in expected if name != "python"])
    for name, version in expected.items():
        if actual.get(name) != version:
            problems.append(f"{name} is {actual.get(name)}, the state has {version}")
    for name, repository in checkouts.items():
        if name in state and tree_of(repository) != state[name]["tree"]:
            problems.append(f"{name} at {repository} is not the state's tree")
    return problems


def checkouts() -> dict[str, Path]:
    """The PorePy and pp_solvers checkouts ``campaign_env.sh`` puts on the path."""
    return {
        "porepy": Path(os.environ.get("POREPY_WORKTREE", "/workdir/porepy-coso")),
        "pp_solvers": Path("/workdir/pp_solvers-notconverged"),
    }


def run_fingerprint(spec: dict, directory: Path, output: Path) -> Path:
    """Run the fingerprint's command into ``output``; return the telemetry it wrote."""
    command = [
        part.replace("{output}", str(output)).replace("{fingerprint}", str(directory))
        for part in spec["command"]
    ]
    environment_script = HARNESS / "scripts" / "campaign_env.sh"
    finished = subprocess.run(
        [str(environment_script), *command],
        cwd=HARNESS,
        capture_output=True,
        text=True,
    )
    if finished.returncode != 0:
        raise FingerprintRunFailed(
            f"command exited {finished.returncode}:\n{finished.stderr[-2000:]}"
        )
    for telemetry in output.glob(spec["telemetry"]):
        return telemetry
    raise FingerprintRunFailed(f"no file {spec['telemetry']} in {output}")


def check_fingerprint(
    state_name: str, name: str, directory: Path, record: bool
) -> bool:
    spec = tomllib.loads((directory / "fingerprint.toml").read_text())
    with tempfile.TemporaryDirectory() as scratch:
        try:
            telemetry = run_fingerprint(spec, directory, Path(scratch) / "run")
        except FingerprintRunFailed as error:
            print(f"{state_name}/{name}: the run failed: {error}")
            return False
        result = read_records(telemetry)
    reference_path = directory / "reference.jsonl.gz"
    if record:
        with gzip.open(reference_path, "wt") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in result)
        print(f"{state_name}/{name}: recorded {len(result)} records")
        return True
    difference = first_difference(read_records(reference_path), result)
    if difference is None:
        print(f"{state_name}/{name}: reproduced {len(result)} records")
        return True
    index, path, expected, actual = difference
    print(
        f"{state_name}/{name}: differs at record {index}, {path}: "
        f"{expected!r} against {actual!r}"
    )
    return False


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("states", nargs="*")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--only")
    options = parser.parse_args(arguments)
    states = tomllib.loads((HARNESS / "code_states.toml").read_text())
    selected = options.states or list(states)
    ok = True
    for state_name in selected:
        state = states[state_name]
        directories = sorted((HARNESS / "fingerprints" / state_name).glob("*/"))
        if not directories:
            print(f"{state_name}: no fingerprints")
            continue
        problems = mismatches_with_state(state, checkouts())
        if problems:
            print(f"{state_name}: " + "; ".join(problems))
            return 2
        for directory in directories:
            if options.only in (None, directory.name):
                ok &= check_fingerprint(
                    state_name, directory.name, directory, options.record
                )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
