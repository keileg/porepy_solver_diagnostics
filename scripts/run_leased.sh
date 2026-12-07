#!/usr/bin/env bash
# Run a command under a memory lease, in the campaign environment.
#
#   scripts/run_leased.sh --run NAME [--expected-peak-gb GB] [--case C] [--grid-multiplier M]
#                         [--data-path DIR] -- <command...>
#
# The same environment as campaign_env.sh, plus the lease of /host/PROTOCOL.md: the
# launch is refused (exit 75, nothing started) if the project, the host or the free
# memory cannot take the run, or the project's disk budget is used up. The run is
# registered in $THM_EXCHANGE_DIR/runs/. --expected-peak-gb may be left out once a run
# of the case and grid has been measured. THM_CONTAINER names this container;
# AGENTS_HOST_DIR overrides /host.
# Exit codes: the run's own, 75 refused, 64 bad call, 78 host not configured, 70 the
# wrapper failed. Killing this process by its PID kills the run.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$HERE/launch_run.py" \
    --project thm --container "${THM_CONTAINER:?set THM_CONTAINER}" \
    --wrapper "$HERE/campaign_env.sh" "$@"
