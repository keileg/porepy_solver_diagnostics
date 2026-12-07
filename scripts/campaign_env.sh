#!/usr/bin/env bash
# Run a command with the campaign's PorePy and pp_solvers on the path (appended to the
# ambient PYTHONPATH, which carries petsc4py), single-threaded.
#
# The harness on the path is the checkout this script lives in, so a run from another
# checkout (a review worktree) uses its own code.
# POREPY_WORKTREE selects the PorePy checkout (default: /workdir/porepy-coso).
# Every BLAS/LAPACK library runs on one thread, with MKL's dynamic adjustment off: MKL's
# threaded reductions make a trajectory depend on the thread count, MKL may lower that
# count under load, and MKL also backs PETSc's and hypre's BLAS once pypardiso loaded it.
POREPY_WORKTREE=${POREPY_WORKTREE:-/workdir/porepy-coso}
HARNESS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=/workdir/pp_solvers-notconverged/src:$POREPY_WORKTREE/src:$HARNESS_ROOT:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_DYNAMIC=FALSE
exec "$@"
