# Working on PACL-II

This repository accompanies the numerical experiments in *PACL for compact single-step DG methods, II*. Start with [README.md](README.md) for the build instructions and the commands for the seven experiments.

## Where to make a change

| Task | Entry point |
| --- | --- |
| Find a paper run's mesh size, final time, or method identifier | `run_example.py` |
| Inspect initial states, boundary conditions, mesh refinement, or the time loop | `src/pacl_ii.cpp` |
| Follow a step from local prediction to conservative and entropy fluxes, patch redistribution, and cell limiting | `include/pp/pacl_stepper.hpp` |
| Check the Heun stages, ADER Picard iteration, or RK entropy reconstruction | `include/pp/predictor.hpp` and `include/pp/pacl_stepper.hpp` |
| Inspect entropy diagnostics and the ordering of 1D DG plotting nodes | `include/pp/pacl_output.hpp` and `include/pp/line_plot_order.hpp` |
| Generate the WENO5 reference for the interacting blast waves | `src/blast_weno_reference.cpp` |

## Numerical conventions

- The paper runs use quadratic DG elements and third-order time stepping. The internal method key `ssp` selects the three-stage Heun cRKDG3 tableau. It reconstructs entropy states at three left Gauss–Radau nodes using the Heun stages. Evaluate the entropy face contribution on each side with the same conservative flux and normal, then average.
- ADER3 uses two local Picard updates followed by one conservative corrector. Its predictor and entropy flux use three left Gauss–Radau nodes. Its conservative corrector uses two. LWDG3 integrates the volume flux analytically and uses three left Gauss–Radau nodes for the face and entropy fluxes.
- Preserve the order of the limiter operations. First check the patch average for admissibility and entropy feasibility. In patch redistribution and cell scaling, determine the physically admissible endpoint before applying the entropy secant.
- In 1D spatial output, keep nodes in nondecreasing physical X order and retain both DG traces at each interface, left trace first. Keep cell means associated with their original cells.

## Checking a change

Use a fresh output directory for each run. After building, use the short transport command in the README for a basic MPI check. For mixed-mesh or boundary changes, use the coarse diffraction command there. Its 1,871 cells exercise the same input mesh and boundary code used by the shock diffraction experiment.

Check the final time and cell count in `success.csv`. For an accuracy change, run `python3 run_example.py 6.1 all` and use `python3 convergence.py runs` to inspect the errors and orders. For an open-boundary entropy check, use `H1_balance` in `entropy.csv`. It adds cumulative outward numerical entropy transport to the change in domain-integrated entropy.
