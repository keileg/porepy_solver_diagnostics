"""In a failed attempt, does the producer overshoot come before the residual grows?

Usage: coso_ordering.py <telemetry_main.jsonl> <first day> <last day>

Per iteration k of every attempt in the window (update k, then the residual at the
state it produced):
  res     the global residual norm after update k, and '^' where it exceeds the
          smallest norm reached so far in the attempt by more than 10x;
  wres    the largest producer well-cell residual (mass or energy), '^' likewise;
  inc     the global increment norm of update k;
  r       per producer, the largest overshoot ratio of update k (coso_overshoot_iters),
          '!' if above 1;
  flips   producer face fluxes whose sign differs from the previous iterate;
  cap     '*' if update k put a well temperature on a bound.
Then a one-line verdict per attempt: the first update with r > 1, the first with
residual growth (global, and producer well), the first cap and the first flip.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import PRODUCERS, attempts_starting_in, read_attempts  # noqa: E402

import coso_overshoot_iters as oi  # noqa: E402


def producer(iteration, name):
    return next(w for w in iteration["wells"]["wells"] if w["well_name"] == name)


def well_residual(iteration):
    out = 0.0
    for name in PRODUCERS:
        for values in producer(iteration, name)["residuals"].values():
            out = max(out, float(np.max(np.abs(values))))
    return out


def flips(before, after):
    count = 0
    for name in PRODUCERS:
        a = np.asarray(producer(before, name)["faces"]["darcy_flux"])
        b = np.asarray(producer(after, name)["faces"]["darcy_flux"])
        count += int(np.sum(np.sign(a) * np.sign(b) < 0))
    return count


def max_r(before, after):
    out = {}
    for name in PRODUCERS:
        rows = oi.overshoot(producer(before, name), producer(after, name))
        out[name] = max((row[0] for row in rows), default=0.0)
    return out


def first(flags):
    return next((k + 1 for k, f in enumerate(flags) if f), None)


def main():
    attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
    for attempt in attempts_starting_in(
        attempts, float(sys.argv[2]), float(sys.argv[3])
    ):
        previous = [a for a in attempts if a.successful and a.index < attempt.index]
        status = f"ok {attempt.dt:6.1f}s" if attempt.successful else "FAILED"
        states = [previous[-1].iterations[-1]] + attempt.iterations
        print(f"[{attempt.index:3d}] {status}")
        res_min = wres_min = np.inf
        over, grow, wgrow, capped, flipped = [], [], [], [], []
        for k in range(1, len(states)):
            it = states[k]
            res = it["convergence_info"]["res_abs"]["norm"]
            inc = it["convergence_info"]["inc_abs"]["norm"]
            wres = well_residual(it)
            g, wg = res > 10 * res_min, wres > 10 * wres_min
            res_min, wres_min = min(res_min, res), min(wres_min, wres)
            r = max_r(states[k - 1], it)
            f = flips(states[k - 1], it)
            c = oi.clipped(it)
            over.append(max(r.values()) > 1)
            grow.append(g)
            wgrow.append(wg)
            capped.append(c)
            flipped.append(f > 0)
            rs = " ".join(f"{v:7.2f}{'!' if v > 1 else ' '}" for v in r.values())
            print(
                f"   {k:2d} res {res:8.1e}{'^' if g else ' '} wres {wres:8.1e}{'^' if wg else ' '} "
                f"inc {inc:8.1e} r {rs} flips {f:2d} {'*' if c else ''}"
            )
        print(
            f"   => first r>1 {first(over)}, residual growth {first(grow)}, well residual "
            f"growth {first(wgrow)}, cap {first(capped)}, flip {first(flipped)}"
        )


if __name__ == "__main__":
    main()
