"""Check this container's GitHub access against what an agent is meant to have.

    python scripts/check_github_access.py [--probe-upstream] <clone> [<clone> ...]

An agent must act with a fine-grained token that cannot reach the upstream repositories
(``pmgbergen``, ``IvarStefansson``), and its clones must not be able to push there even
if a broader credential were present. The check fails (exit code 1) if git would send a
token that is not fine-grained (e.g. a login forwarded from the host), or if a clone can
push to an upstream repository. With ``--probe-upstream`` it also asks GitHub whether
the token is accepted for a push to each upstream repository the clones fetch from. The
token is never printed. Standard library only, so it runs outside the PorePy
environment.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

UPSTREAM_OWNERS = ("pmgbergen", "IvarStefansson")
FINE_GRAINED_PREFIX = "github_pat_"


def credential_token(host: str = "github.com") -> str:
    """Return the token git would send to ``host``, or an empty string."""
    answer = subprocess.run(
        ["git", "credential", "fill"],
        input=f"protocol=https\nhost={host}\n\n",
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        timeout=30,
    ).stdout
    fields = dict(line.split("=", 1) for line in answer.splitlines() if "=" in line)
    return fields.get("password", "")


def token_is_fine_grained(token: str) -> bool:
    """Whether ``token`` is a fine-grained token (a forwarded login is not)."""
    return token.startswith(FINE_GRAINED_PREFIX)


def _points_upstream(url: str) -> bool:
    lowered = url.lower()
    return any(f"github.com/{owner.lower()}/" in lowered for owner in UPSTREAM_OWNERS)


def pushable_upstream_remotes(clone: Path) -> list[str]:
    """Remotes of ``clone`` whose push URL points to an upstream repository.

    A remote without its own push URL pushes to its fetch URL.
    """
    remotes = subprocess.run(
        ["git", "-C", str(clone), "remote"], capture_output=True, text=True
    ).stdout.split()
    return [
        remote
        for remote in remotes
        if _points_upstream(
            subprocess.run(
                ["git", "-C", str(clone), "remote", "get-url", "--push", remote],
                capture_output=True,
                text=True,
            ).stdout
        )
    ]


def token_can_push(token: str, repository: str) -> bool:
    """Whether ``token`` is accepted for a push to ``repository`` (``owner/name``).

    Asks for the list of references that git requests before a push. Nothing is sent
    and no reference changes; GitHub refuses the request when the token has no write
    access.
    """
    url = f"https://github.com/{repository}.git/info/refs?service=git-receive-pack"
    login = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    request = urllib.request.Request(url, headers={"Authorization": f"Basic {login}"})
    try:
        with urllib.request.urlopen(request, timeout=20):
            return True
    except urllib.error.HTTPError:
        return False


def upstream_repositories(clone: Path) -> set[str]:
    """The ``owner/name`` of every upstream repository ``clone`` fetches from."""
    urls = subprocess.run(
        ["git", "-C", str(clone), "remote", "-v"], capture_output=True, text=True
    ).stdout.split()
    names = {
        "/".join(url.removesuffix(".git").split("github.com/")[-1].split("/")[:2])
        for url in urls
        if "github.com/" in url
    }
    return {name for name in names if name.split("/")[0] in UPSTREAM_OWNERS}


def main(arguments: list[str]) -> int:
    probe = "--probe-upstream" in arguments
    clones = [Path(a) for a in arguments if not a.startswith("--")]
    token = credential_token()
    failures = []
    if not token_is_fine_grained(token):
        failures.append("git hands out a token that is not fine-grained")
    for clone in clones:
        for remote in pushable_upstream_remotes(clone):
            failures.append(f"{clone}: remote '{remote}' can push to upstream")
    if probe and token:
        for repository in sorted({r for c in clones for r in upstream_repositories(c)}):
            if token_can_push(token, repository):
                failures.append(f"the token is accepted for a push to {repository}")
    print("\n".join(failures) if failures else "GitHub access as intended")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
