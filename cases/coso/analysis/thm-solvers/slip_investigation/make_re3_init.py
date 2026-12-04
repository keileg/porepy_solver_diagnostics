"""Write run_example_3 reduced to its initialisation, on the coarse grid.

Changes against Coso 2f95e65's run_example_3.py, nothing else:
- cell sizes x4 (as the runscripts' cell_size_multiplier 4: 1272/304/152 m);
- monolithic Newton with a direct linear solve (the steady state does not depend on the
  scheme; the coarse system is small);
- the debugging block that evaluates an energy-balance operator after
  prepare_simulation is removed (it uses API that no longer exists);
- after the friction back-computation, the per-fault coefficients and the fault
  tractions are written to init_summary.json and the script stops before the main run
  (whose old well API no longer exists).
"""

from pathlib import Path
import sys

src = Path(sys.argv[1])
text = src.read_text()


def rep(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


rep(
    "                    refinement *= 0.7\n",
    "                    refinement *= 0.7 * 4.0\n",
)
rep('SOLVER_SCHEME = "sequential"\n', 'SOLVER_SCHEME = "monolithic"\n')
start = text.index("                grids = [init_model.mdg.subdomains(dim=1)[0]]\n")
end = text.index(
    "                if RESTART_FROM_CRASH:\n                    # init_model.prepare_simulation() above already"
)
text = text[:start] + text[end:]
rep(
    "                t0_init = time.perf_counter()\n                nonlinear_solver = set_nonlinear_solver(\n"
    "                    iterative_linear_solver=USE_ITERATIVE_SOLVER,\n",
    "                t0_init = time.perf_counter()\n                nonlinear_solver = set_nonlinear_solver(\n"
    "                    iterative_linear_solver=False,\n",
)
rep(
    '                    solid_values_local["friction_coefficient"] = max(\n'
    "                        friction_coeffs.values()\n                    )\n",
    '                    solid_values_local["friction_coefficient"] = max(\n'
    "                        friction_coeffs.values()\n                    )\n"
    "                    _summary = {'friction_coefficients': {k: float(v) for k, v in friction_coeffs.items()},\n"
    "                                'init_wall_time': time.perf_counter() - t0_init, 'faults': {}}\n"
    "                    for _sd in init_model.mdg.subdomains(dim=2):\n"
    "                        _t = init_model.evaluate_and_scale([_sd], 'contact_traction', '-').reshape((3, -1), order='F')\n"
    "                        _c = init_model.evaluate_and_scale([_sd], 'characteristic_contact_traction', 'Pa')\n"
    "                        _r = np.linalg.norm(_t[:-1], axis=0) / np.abs(_t[-1])\n"
    "                        _summary['faults'][init_model.fracture_names()[_sd.frac_num]] = {\n"
    "                            'frac_num': int(_sd.frac_num), 'cells': int(_sd.num_cells),\n"
    "                            'tau_over_sigma_n_median': float(np.median(_r)), 'tau_over_sigma_n_max': float(_r.max()),\n"
    "                            'sigma_n_MPa_median': float(np.median(_t[-1] * _c) / 1e6),\n"
    "                            'tau_MPa_median': float(np.median(np.linalg.norm(_t[:-1], axis=0) * _c) / 1e6)}\n"
    "                    Path('init_summary.json').write_text(json.dumps(_summary, indent=1))\n"
    "                    print('INIT SUMMARY', json.dumps(_summary))\n"
    "                    raise SystemExit(0)\n",
)
Path(sys.argv[2]).write_text(text)
print("ok")
