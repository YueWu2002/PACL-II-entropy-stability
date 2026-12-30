# PACL-II reproducibility package

**PACL for compact single-step DG methods, II: Fully discrete multi-entropy stability for hyperbolic conservation laws**

Yue Wu and Zheng Sun

This archive provides the solvers, mesh inputs and commands for reproducing the seven main numerical experiments in the paper. It covers the smooth transport convergence study, scalar entropy selection, Euler density profiles and contours, and cumulative entropy balances. Run the commands from the extracted `PACL-II/` directory. All initial and boundary data are specified in the source. The runs generate their own output.

## Files and input data

| Path | Purpose |
| --- | --- |
| `CMakeLists.txt` | Builds the MPI solver and the separate blast reference executable. |
| `run_example.py` | Selects the initial data, mesh, method and final time for each experiment. |
| `convergence.py` | Reads the smooth transport errors and prints a CSV of errors and orders. |
| `src/pacl_ii.cpp` | Defines the cases, boundary states, mesh refinement, time loop, diagnostics and scalar reference profiles. |
| `include/pp/pacl_stepper.hpp`, `include/pp/predictor.hpp` | Local prediction, flux assembly, patch redistribution and cell scaling. |
| `include/pp/pacl_physics.hpp`, `include/pp/euler.hpp`, `include/pp/scalar.hpp` | Physical and numerical fluxes, admissibility, entropy functions and wave speeds. |
| `include/pp/pacl_geometry.hpp`, `include/pp/quadrature.hpp` | Local geometry, spatial integration and CFL factors. |
| `include/pp/wedge_initial.hpp`, `include/pp/wedge_boundary.hpp` | Incident shocks and exterior states for the two wedge problems. |
| `include/pp/riemann_reference.hpp` | Exact Euler Riemann solver for the Lax comparison. |
| `src/blast_weno_reference.cpp`, `include/pp/weno5.hpp`, `include/pp/blast_wave.hpp` | Independent SSPRK3 finite-difference WENO5 reference with the blast initial data. |
| `include/pp/pacl_output.hpp`, `include/native_output.hpp`, `include/ldg_density.hpp` | Entropy histories, field output, checkpoints and density gradients. |
| `meshes/diffraction120_r0.msh` | Gmsh mesh with 1,871 cells. MFEM refines it three times. |
| `meshes/schardin134.msh` | Upper half of the Schardin domain with 321 cells. MFEM refines it four times. |
| `AGENTS.md`, `LICENSE` | Maintenance notes and license terms. |

The solver constructs the uniform meshes at runtime. Keep both supplied meshes in their original locations.

## Discretization

All runs use quadratic DG polynomials and third-order time integration. Spatial integration uses three Gauss points per edge and per tensor direction and a degree-four interior triangle rule. The solver uses HLL fluxes with scalar characteristic speeds or Einfeldt wave speeds for Euler. The three method keys select the following schemes.

- `crkdg3` uses the three-stage Heun method and reconstructs entropy states at three left Gauss–Radau nodes.
- `ader3` uses two local Picard updates with three left Gauss–Radau nodes. The conservative volume and face corrector uses the two left Gauss–Radau nodes 0 and 2/3 with weights 1/4 and 3/4.
- `lwdg3` integrates the local Taylor volume flux analytically and uses three left Gauss–Radau nodes for face fluxes.

All methods use three left Gauss–Radau nodes for entropy integration. The two one-sided entropy contributions share the same conservative face flux and normal and are averaged. PACL enforces admissibility before entropy limiting, without additional oscillation damping. The trial CFL factor is approximately 0.438967. Failed patch checks trigger time-step halving and recomputation. The patch entropy tolerance is 1e-11. Scalars are bounded over the whole polynomial. Euler runs use gamma = 1.4, density and pressure floors of 1e-13 and the mathematical entropy `-rho*log(p/rho^gamma)/(gamma-1)`.

## Build

Use Linux, CMake 3.20 or later, Python 3.8 or later, a C++17 MPI compiler, an MPI-enabled double-precision MFEM installation with HYPRE and METIS, and TecIO with high-order FEMixed SZL support. The tested versions are MFEM 4.10.1 and Tecplot 360 2024 R1. Install these dependencies separately. Use a consistent MPI implementation for MFEM, the compiler wrapper and the launcher. When building MFEM with CMake, enable MFEM_USE_MPI and MFEM_USE_METIS and supply the HYPRE and METIS installation prefixes. Set MFEM_DIR to the directory containing MFEMConfig.cmake and TEC_HOME to the installation containing include/TECIO.h and bin/libtecio.so.

From the extracted directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=mpicxx -DMFEM_DIR="$MFEM_DIR"
cmake --build build -j 2
```

CMake also accepts explicit TECIO_INCLUDE and TECIO_LIBRARY paths. If the MFEM export references bare HYPRE and METIS libraries supplied by an MFEM superbuild, pass `-DMFEM_TPL_ROOT=/path/to/fetch` with the hypre/lib and metis/lib installation directories beneath it.

## Check the installation

Use fresh output directories. These short runs check the periodic and mixed-mesh paths.

```sh
export OMP_NUM_THREADS=1
mpiexec -n 2 build/pacl_ii transport line j2 ssp 20 1 0.001 smoke
mpiexec -n 2 build/pacl_ii diffraction120 mixed default ssp 1871 1 1e-6 smoke-diffraction
cat smoke/success.csv smoke-diffraction/success.csv
```

Check for 20 cells at time 0.001 and 1,871 cells at time 0.000001. The direct driver accepts example, geometry, data key, method key (`ssp`, `ader`, `lw`), Nx or cell count, Ny, final time and output directory, in that order.

## Run the experiments

The numeric IDs below are command-line keys defined in `run_example.py`. Each command runs all three methods sequentially. Replace `all` with a single method key to select one. Use an MPI allocation appropriate for the problem. The rank counts below are examples. For Slurm with PMIx, replace the launcher with e.g. `'srun --export=ALL --mpi=pmix -n 100'` inside a matching allocation.

```sh
export OMP_NUM_THREADS=1
python3 run_example.py 6.1 all --launcher 'mpiexec -n 2'    # smooth transport
python3 run_example.py 6.2 all --launcher 'mpiexec -n 8'    # Buckley–Leverett
python3 run_example.py 6.3 all --launcher 'mpiexec -n 4'    # Lax shock tube
python3 run_example.py 6.4 all --launcher 'mpiexec -n 4'    # blast waves
python3 run_example.py 6.5 all --launcher 'mpiexec -n 100'  # double Mach reflection
python3 run_example.py 6.6 all --launcher 'mpiexec -n 100'  # shock diffraction
python3 run_example.py 6.7 all --launcher 'mpiexec -n 100'  # Schardin
```

The default output is `runs/<ID>/<method>/<data>/<Nx>x<Ny>/`. Use `--output PATH` for a fresh output root and `--build PATH` for another build directory. For mixed meshes Nx is the total cell count and Ny is 1. Check `configuration.csv` for the settings, `progress.csv` and `rejections.csv` for step diagnostics, and `success.csv` for the attained time, accepted steps and global cell count. Each entropy choice has its own subdirectory.

## Reproduce the numerical results

### Smooth transport with a flat minimum

The periodic unit interval uses the initial profile `1 + (1 - cos(2*pi*x))^2`, bounds [0, 6] and simultaneous quadratic and exponential entropy constraints. At time 1 the exact profile returns to its initial position. After the transport runs, use

```sh
python3 convergence.py runs > convergence.csv
```

The script reads `j2/<N>x1/square_exp/errors.csv` for N = 20, 40, 80, 160 and reports the L2 error and log2 of the coarse-to-fine error ratio. Check for approximately third-order convergence on the fine grids. Inspect `polynomial_bounds.csv` in each run directory for extrema over all accepted states.

### Buckley–Leverett entropy selection

Use 320 cells on [-0.5, 0.5] at time 1. The data directories `up` and `down` select left/right values (-3, 3) and (2, -2). For each method and jump, overlay the four solutions from `square`, `phi`, `shifted_phi` and `pair`. They enforce u²/2, Phi(u), Phi(u-1) and the last two Phi entropies together, respectively, where `Phi(z) = z*atan(20*z) - log(1+400*z^2)/40`. Compare both jumps against the Riemann reference.

For scalar nodal profiles plot `U` against `X` in `final.szplt`. Keep the two traces at a shared coordinate in file order. For a cell-average comparison use `x`, `numerical_mean` and `reference_mean` in `profile.csv`. The reference column contains averages over the indicated cell intervals.

### Euler density profiles

Use the `default` data directory and the `physical` entropy folder for every Euler case. For example, open `runs/6.3/crkdg3/default/200x1/physical/final.szplt` in Tecplot. Plot `Density` against `X` for the nodal solution. Use `Density_mean` for cell averages. In each case compare the three methods at the same final time.

- **Lax shock tube.** Use 200 cells on [0, 1] at time 0.13. The discontinuity starts at x = 0.5. Plot `reference_mean` against `x` in `profile.csv` for the exact Riemann density averaged over each cell. Compare with `numerical_mean`.
- **Interacting blast waves.** Use 400 cells on [0, 1] with reflecting walls at time 0.038. Generate the independent 4,096-cell reference once with the serial command below. Overlay `Density` against `X` from `runs/blast-reference/profile.csv`. Check `verification.json` for the reference run.

```sh
build/blast_weno_reference 4096 0.038 runs/blast-reference
```

### Euler density contours

Open each method's `physical/final.szplt` as a Cartesian 2D dataset. Select nodal `Density`, enable contours and hide mesh lines. Set equally spaced levels including both endpoints. Display both triangle and quadrilateral zones on mixed meshes.

| Experiment | Grid | Time | Levels | Density range |
| --- | --- | --- | --- | --- |
| Double Mach reflection | 960 x 240 quadrilaterals | 0.2 | 25 | [1.5, 25] |
| 120-degree shock diffraction | 119,744 mixed cells | 0.9 | 20 | [0.04, 8.1] |
| Schardin at Mach 1.34 | 82,176 mixed cells | 1.46 | 30 | [0.6, 2.9] |

Show only the computed upper half for Schardin. The intermediate fields `snapshot_T0.521.szplt` and `snapshot_T1.104.szplt` are also available in the same directory.

### Cumulative entropy balance

For each Euler experiment, plot `H1_balance` versus `Time` in `physical/entropy.csv` or `physical/entropy.szplt` for the three methods. The balance starts at zero and equals `H1_change_initial + H1_boundary_total`. Here `H1` is the integrated mathematical entropy and the boundary term accumulates outward numerical entropy transport over accepted steps. Check for a nonincreasing balance up to numerical tolerance. Use CSV for quantitative checks. Tecplot fields and histories use single precision. The per-rank `.dg`, `.mesh` and `.json` files preserve the DG solution and mesh metadata for further analysis.

## License

The release is distributed under the MIT License (LICENSE). Obtain MFEM, MPI, HYPRE, METIS and TecIO separately under their respective licenses.
