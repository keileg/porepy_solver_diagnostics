"""Memory leases on the host shared by agent projects (``PROTOCOL.md``, version 1).

Every launch takes a lease in ``<host>/leases/`` under an ``flock``, after checking the
project's memory limit, the host total for agents and the memory the host has available.
The lease says how much memory the run expects to use, and is kept alive by a heartbeat.
Another project's launcher may remove a stale lease. The protocol, not this file, is the
contract between projects; this is the reference implementation, standard library only,
so that another project may copy the one file.

"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
HEARTBEAT_SECONDS = 60
EXPIRY = timedelta(minutes=15)
PROJECT_MARGIN_GB = 1.0
"""Added to the leases before they are compared with a memory limit."""
AVAILABLE_MARGIN_GB = 2.0
"""The memory the host must have available beyond the run's expected peak."""

EXIT_REFUSED = 75
"""``EX_TEMPFAIL``: nothing was started; a caller waits and tries again."""
EXIT_USAGE = 64
EXIT_CONFIGURATION = 78

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
NAME = re.compile(r"[a-z0-9_-]+")
CORE_FIELDS = ("protocol", "project", "container", "run", "memory_gb", "boot_id")


class Refused(Exception):
    """A launch the checks do not allow now (exit code 75)."""


class ConfigurationError(Exception):
    """The host's configuration is missing or unusable (exit code 78)."""


class UsageError(Exception):
    """A call that cannot be right, such as a name with a dot in it (exit code 64)."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Host:
    """The host directory and the sources of time, boot id and available memory."""

    directory: Path = field(
        default_factory=lambda: Path(os.environ.get("AGENTS_HOST_DIR", "/host"))
    )
    meminfo: Path = Path("/proc/meminfo")
    boot_id_file: Path = Path("/proc/sys/kernel/random/boot_id")
    now: Callable[[], datetime] = utc_now

    @property
    def leases(self) -> Path:
        return self.directory / "leases"

    def boot_id(self) -> str:
        return self.boot_id_file.read_text().strip()

    def memory_available_gb(self) -> float:
        for line in self.meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
        raise ConfigurationError(f"no MemAvailable in {self.meminfo}")


def check_name(kind: str, name: str) -> None:
    """Raise :class:`UsageError` unless ``name`` is a valid project, container, run."""
    if not NAME.fullmatch(name):
        raise UsageError(f"{kind} {name!r}: only a-z, 0-9, '-' and '_' are allowed")


def format_time(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime(TIME_FORMAT)


def parse_time(text: str) -> datetime:
    return datetime.strptime(text, TIME_FORMAT).replace(tzinfo=timezone.utc)


def read_limits(host: Host, project: str) -> dict[str, Any]:
    """The limits of ``project`` and the host total: ``memory_gb``, ``disk_gb`` and
    ``agents_memory_gb`` (None if unset).

    Raises:
        ConfigurationError: ``limits.json`` is missing or malformed, or has no entry for
            the project, which then may not launch.

    """
    path = host.directory / "limits.json"
    try:
        limits = json.loads(path.read_text())
        entry = limits["projects"][project]
        return {
            "memory_gb": float(entry["memory_gb"]),
            "disk_gb": float(entry["disk_gb"]),
            "agents_memory_gb": limits.get("agents_memory_gb"),
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConfigurationError(f"{path}: {type(error).__name__}: {error}") from error


def read_lease(path: Path) -> dict[str, Any] | None:
    """The lease in ``path``, or None if its core fields are missing or malformed.

    A lease of a newer protocol version is read by its core fields alone; fields it adds
    are kept but never interpreted.

    """
    try:
        lease = json.loads(path.read_text())
        if not isinstance(lease, dict) or any(f not in lease for f in CORE_FIELDS):
            return None
        valid = (
            isinstance(lease["protocol"], int)
            and all(isinstance(lease[f], str) for f in CORE_FIELDS[1:4] + ("boot_id",))
            and isinstance(lease["memory_gb"], (int, float))
            and not isinstance(lease["memory_gb"], bool)
            and lease["memory_gb"] >= 0
        )
        if not valid:
            return None
        lease["heartbeat_time"] = parse_time(lease["heartbeat"])
        return lease
    except (OSError, ValueError, KeyError, TypeError):
        return None


def lease_files(host: Host) -> list[Path]:
    """The lease files: ``*.json`` directly in ``leases/``, never temporary files."""
    return sorted(
        path for path in host.leases.glob("*.json") if not path.name.startswith(".")
    )


def write_atomically(path: Path, content: str) -> None:
    """Replace ``path`` by ``content`` so that a reader sees the old or the new file."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(content)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@contextmanager
def locked(host: Host) -> Iterator[None]:
    """Hold the exclusive lock on ``leases/.lock``."""
    host.leases.mkdir(parents=True, exist_ok=True)
    with open(host.leases / ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def remove_stale_leases(host: Host, remover: str) -> list[Path]:
    """Remove every stale lease, of any project, and log each removal.

    A lease is stale if its boot id differs from the current one, or its heartbeat is
    older than 15 minutes. A lease without valid core fields has no heartbeat to read,
    so its file's modification time stands in for it.

    Parameters:
        host: The host directory.
        remover: ``<project>.<container>`` of the launcher, for the log line.

    Returns:
        The files of leases that are malformed and not yet old enough to remove: they
        cannot be counted, so a launch must wait for them.

    """
    now, boot_id = host.now(), host.boot_id()
    blocking = []
    for path in lease_files(host):
        lease = read_lease(path)
        if lease is None:
            modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            if now - modified > EXPIRY:
                _remove(host, path, "malformed", remover)
            else:
                blocking.append(path)
            continue
        if lease["protocol"] > PROTOCOL_VERSION:
            logger.warning(
                "%s follows protocol %s: counted by its core",
                path.name,
                lease["protocol"],
            )
        if lease["boot_id"] != boot_id:
            _remove(host, path, "boot_id", remover)
        elif now - lease["heartbeat_time"] > EXPIRY:
            _remove(host, path, "heartbeat", remover)
    return blocking


def _remove(host: Host, path: Path, reason: str, remover: str) -> None:
    path.unlink(missing_ok=True)
    line = f"{format_time(host.now())} {path.name} {reason} {remover}\n"
    with open(host.leases / "removed.log", "a") as log:
        log.write(line)
    logger.info("removed %s (%s)", path.name, reason)


def leased_memory_gb(host: Host, project: str | None = None) -> float:
    """The expected peaks of the leases in place, of ``project`` or of every project."""
    total = 0.0
    for path in lease_files(host):
        lease = read_lease(path)
        if lease is not None and project in (None, lease["project"]):
            total += lease["memory_gb"]
    return total


@dataclass
class Lease:
    """A lease this process holds."""

    host: Host
    path: Path
    content: dict[str, Any]

    def heartbeat(self) -> None:
        """Rewrite the heartbeat, and the whole lease if it has been removed."""
        self.content["heartbeat"] = format_time(self.host.now())
        write_atomically(self.path, json.dumps(self.content))

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


def acquire(
    host: Host,
    project: str,
    container: str,
    run: str,
    memory_gb: float,
    extra: dict[str, Any] | None = None,
) -> Lease:
    """Check that the run may start and take its lease, under the lock.

    Parameters:
        host: The host directory.
        project, container, run: The names in the lease file's name.
        memory_gb: The run's expected peak.
        extra: Further fields for the lease, such as the case. They may not change the
            core fields.

    Returns:
        The lease, with its first heartbeat written.

    Raises:
        UsageError: A name is invalid, or the peak is not a positive number.
        ConfigurationError: The host directory or the project's limits are missing.
        Refused: A check refuses now: a malformed lease in the way, a lease with this
            run name already held, the project's memory limit, the host total, or the
            available memory.

    """
    for kind, name in (("project", project), ("container", container), ("run", run)):
        check_name(kind, name)
    if not memory_gb > 0:
        raise UsageError(f"expected peak {memory_gb!r} GB is not a positive number")
    if not host.directory.is_dir():
        raise ConfigurationError(f"{host.directory} is not a directory")
    limits = read_limits(host, project)
    with locked(host):
        blocking = remove_stale_leases(host, f"{project}.{container}")
        if blocking:
            raise Refused(f"cannot count the malformed lease {blocking[0].name}")
        path = host.leases / f"{project}.{container}.{run}.json"
        if path.exists():
            raise Refused(f"{path.name} is held by a run that is still alive")
        _check_memory(host, project, memory_gb, limits)
        content = {
            **(extra or {}),
            "protocol": PROTOCOL_VERSION,
            "project": project,
            "container": container,
            "run": run,
            "memory_gb": memory_gb,
            "boot_id": host.boot_id(),
            "heartbeat": format_time(host.now()),
        }
        write_atomically(path, json.dumps(content))
    return Lease(host, path, content)


def _check_memory(
    host: Host, project: str, memory_gb: float, limits: dict[str, Any]
) -> None:
    project_total = leased_memory_gb(host, project) + memory_gb + PROJECT_MARGIN_GB
    if project_total > limits["memory_gb"]:
        raise Refused(
            f"project {project}: leases {project_total:.1f} GB with this run and the "
            f"margin exceed its limit {limits['memory_gb']:.1f} GB"
        )
    host_limit = limits["agents_memory_gb"]
    host_total = leased_memory_gb(host) + memory_gb + PROJECT_MARGIN_GB
    if host_limit is not None and host_total > host_limit:
        raise Refused(
            f"host: leases of all projects {host_total:.1f} GB with this run and the "
            f"margin exceed the agents' total {host_limit:.1f} GB"
        )
    available = host.memory_available_gb()
    if available < memory_gb + AVAILABLE_MARGIN_GB:
        raise Refused(
            f"host: {available:.1f} GB available, below the run's {memory_gb:.1f} GB "
            f"and the margin {AVAILABLE_MARGIN_GB:.1f} GB"
        )
