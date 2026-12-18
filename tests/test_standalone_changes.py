"""Tests of the classification of changes between versions of a standalone runscript.

A failure most likely means that a version change is reported as harmless although a run
would see it (a moved constant, a changed default, a changed imported module), or as a
change although only comments moved, so that a fingerprint is recorded again for
nothing.

"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "standalone_changes.py"
NAME = "runscript_4_standalone.py"

BASE = '''"""Description of the run."""

import numpy as np
from physical_model import friction

CELL_SIZE_MULTIPLIER = 4.0  # [-]
CELL_SIZE_BOUNDARY = 318.0 * CELL_SIZE_MULTIPLIER


class Model(Base):
    """A model."""

    def method(self):
        """Doc."""
        return CELL_SIZE_MULTIPLIER


def run(x):
    # A comment.
    return x + 1


if __name__ == "__main__":
    run(1)
'''

MODULE = '''"""Friction."""


def friction(x):
    return 0.9 * x
'''


@pytest.fixture(scope="module")
def changes():
    spec = importlib.util.spec_from_file_location("standalone_changes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Repository:
    """A throwaway Coso-like git repository."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir()
        self.git("init", "-q")

    def git(self, *args: str) -> str:
        return subprocess.run(
            [
                "git",
                "-C",
                str(self.path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, **files: str) -> str:
        """Commit the files; ``a__py`` stands for ``a.py``, ``_slash_`` for ``/``."""
        for name, text in files.items():
            target = self.path / name.replace("__", ".").replace("_slash_", "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        self.git("add", ".")
        self.git("commit", "-q", "-m", "version")
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path):
    repo = Repository(tmp_path / "coso")
    repo.first = repo.commit(runscript_4_standalone__py=BASE, physical_model__py=MODULE)
    return repo


def classify(changes, repository, new_commit):
    return changes.compare(repository.first, new_commit, NAME, repository.path)


def test_same_commit_is_identical(changes, repository):
    assert classify(changes, repository, repository.first).verdict == "identical"


def test_comments_docstrings_and_formatting_are_docs_only(changes, repository):
    edited = (
        BASE.replace('"""Description of the run."""', '"""A new description."""')
        .replace("# A comment.", "# Another comment, longer.")
        .replace("CELL_SIZE_MULTIPLIER = 4.0  # [-]", "CELL_SIZE_MULTIPLIER = 4.0")
        .replace("run(1)", "run( 1 )")
    )
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    assert report.verdict == "docs-only"
    assert (
        changes.main([repository.first, "HEAD", "--repository", str(repository.path)])
        == 0
    )


def test_a_literal_constant_is_constants_and_named(changes, repository):
    edited = BASE.replace("CELL_SIZE_MULTIPLIER = 4.0", "CELL_SIZE_MULTIPLIER = 3.0")
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    assert report.verdict == "constants"
    script = next(f for f in report.files if f.name == NAME)
    assert script.constants_changed == [("CELL_SIZE_MULTIPLIER", "4.0", "3.0")]
    assert (
        changes.main([repository.first, "HEAD", "--repository", str(repository.path)])
        == 1
    )


def test_a_derived_constant_is_code_and_reported_as_a_constant(changes, repository):
    edited = BASE.replace(
        "318.0 * CELL_SIZE_MULTIPLIER", "300.0 * CELL_SIZE_MULTIPLIER"
    )
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    script = next(f for f in report.files if f.name == NAME)
    assert report.verdict == "code"
    assert script.constants_changed[0][0] == "CELL_SIZE_BOUNDARY"


def test_a_changed_method_is_named_and_only_it(changes, repository):
    edited = BASE.replace(
        "return CELL_SIZE_MULTIPLIER", "return 2 * CELL_SIZE_MULTIPLIER"
    )
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    script = next(f for f in report.files if f.name == NAME)
    assert report.verdict == "code"
    assert script.definitions_changed == ["def Model.method"]


def test_a_changed_base_class_is_reported(changes, repository):
    edited = BASE.replace("class Model(Base):", "class Model(Extra, Base):")
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    script = next(f for f in report.files if f.name == NAME)
    assert report.verdict == "code"
    assert script.definitions_changed == ["class Model"]
    assert script.bases_changed == ["class Model: +Extra"]


def test_reordered_bases_are_reported_as_such(changes, repository):
    """The order of the bases sets the method resolution order."""
    first = repository.commit(
        runscript_4_standalone__py=BASE.replace("(Base)", "(A, B)")
    )
    new = repository.commit(runscript_4_standalone__py=BASE.replace("(Base)", "(B, A)"))
    script = next(
        f
        for f in changes.compare(first, new, NAME, repository.path).files
        if f.name == NAME
    )
    assert script.bases_changed == ["class Model: bases reordered"]


def test_import_changes_are_listed(changes, repository):
    edited = BASE.replace("import numpy as np", "import numpy as np\nimport scipy")
    report = classify(
        changes, repository, repository.commit(runscript_4_standalone__py=edited)
    )
    script = next(f for f in report.files if f.name == NAME)
    assert script.imports_added == ["scipy"]


def test_a_change_in_an_imported_module_counts_though_the_script_is_untouched(
    changes, repository
):
    report = classify(
        changes,
        repository,
        repository.commit(physical_model__py=MODULE.replace("0.9", "0.5")),
    )
    by_name = {f.name: f for f in report.files}
    assert by_name[NAME].verdict == "identical"
    assert by_name["physical_model.py"].verdict == "code"
    assert report.verdict == "code"
    assert by_name["physical_model.py"].definitions_changed == ["def friction"]


def test_a_newly_imported_module_joins_the_closure(changes, repository):
    edited = BASE.replace(
        "from physical_model import friction",
        "from physical_model import friction\nfrom run_config import save",
    )
    new = repository.commit(
        runscript_4_standalone__py=edited, run_config__py="def save():\n    pass\n"
    )
    report = classify(changes, repository, new)
    by_name = {f.name: f for f in report.files}
    assert by_name["run_config.py"].verdict == "code"
    assert by_name["run_config.py"].definitions_added == ["def save"]
    assert report.verdict == "code"


def test_a_module_not_in_the_repository_is_ignored(changes, repository):
    """``numpy`` is imported, but it is not a file of the repository."""
    report = classify(changes, repository, repository.first)
    assert {f.name for f in report.files} == {NAME, "physical_model.py"}


def test_a_changed_data_file_is_data(changes, repository):
    first = repository.commit(data_slash_wellbores__xlsx="one")
    new = repository.commit(data_slash_wellbores__xlsx="two")
    report = changes.compare(first, new, NAME, repository.path)
    assert report.verdict == "data"
    assert report.data_changed == ["data/wellbores.xlsx"]


def test_an_unknown_commit_or_script_is_an_error(changes, repository):
    assert changes.main(["nope", "HEAD", "--repository", str(repository.path)]) == 2
    assert (
        changes.main(
            [
                repository.first,
                "HEAD",
                "--script",
                "missing.py",
                "--repository",
                str(repository.path),
            ]
        )
        == 2
    )


def test_a_module_in_both_commits_is_compared_as_a_file_when_newly_imported(
    changes, repository
):
    """Only its own change counts; that the script now imports it is the script's."""
    plain = repository.commit(
        runscript_4_standalone__py=BASE, run_config__py="def save():\n    pass\n"
    )
    edited = BASE.replace(
        "from physical_model import friction",
        "from physical_model import friction\nfrom run_config import save",
    )
    new = repository.commit(runscript_4_standalone__py=edited)
    report = changes.compare(plain, new, NAME, repository.path)
    by_name = {f.name: f for f in report.files}
    assert by_name["run_config.py"].verdict == "identical"
    assert by_name["run_config.py"].imported == "newly imported"
    assert by_name["run_config.py"].definitions_added == []
    assert "run_config.save" in by_name[NAME].imports_added
