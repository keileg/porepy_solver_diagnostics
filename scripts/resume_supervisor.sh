#!/usr/bin/env bash
# Start the supervisor on a plan, or do nothing if one already runs on it. Safe to run at
# any time, e.g. after a restart of the machine: finished jobs are skipped, a job whose
# process is gone is retried from its latest saved state.
#
# Usage: resume_supervisor.sh [plan.json]   (default: results/coso/series/plan.json)
cd /workdir/solver_experiments || exit 1
plan=${1:-results/coso/series/plan.json}
folder=$(dirname "$plan")
setsid nohup python scripts/supervisor.py "$plan" >> "$folder/supervisor.out" 2>&1 < /dev/null &
sleep 3
tail -n 3 "$folder/alerts.log" 2>/dev/null
