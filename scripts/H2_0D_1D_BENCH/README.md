# H2/air benchmark: 0D ignition and 1D premixed flames

Flamelets database of H2/air at 1 atm (`dtb_params_flmts.yaml`), with a time step of 5e-7 s:
- 0D constant-pressure ignition: 400 reactors, $\phi$ in [0.5, 1.5], $T_0$ in [1600, 1800] K;
- 1D freely propagating premixed flames: 80 flames, $T_0$ = 300 K, $\phi$ in [0.7, 1.3].

Each 0D reactor ends when its temperature changes by less than 0.01 K over a time step (`dT_tolerance`), or at 1 ms.
`T_eq_tolerance` (100 K) is not active: with `mech_H2.yaml` (irreversible forward/backward reactions), the reactors
rest 0.6 to 5.4 K below the HP equilibrium, which a tolerance of a few K would never reach. The kinetic steady state
of each reactor is added 100 times (`steady_state_points`), so that the end of the trajectories is in the database.

20 % of the cases of each type are set aside by the generation (`sim_test_0D.csv`, `sim_test_1D_prem.csv`) and are
the test cases of `nn_testing.yaml`, which ends the 0D cases as the generation. The learning database is `dtb`,
with the inactive points kept (`skip_inactive_points` commented in `dtb_processing.py`: to remove them, uncomment it
and change `database_name` and `database_path`). The tests use the element correction `yk_renormalization: 3`. The
model is written in `MODELS/MODEL_<model_name_suffix>/`.

# Usage

After installing the package (see the main `README.md`), replace `X` with the number of cores:

```bash
mpirun -n X python -m mpi4py generate_0D_dtb.py
python dtb_processing.py
python ann_model_learning.py
mpirun -n X python ann_model_testing.py
```

On orion, the training can be submitted with `sbatch ann_training_gpu.sh` (one GPU) or `ann_training_cpu.sh`.
`sbatch ann_training_multi_gpu.sh` runs a seed study: the training of `networks_params.yaml` with each seed of its
list `SEEDS`, one run per GPU in `RUNS/seed_<s>/` (with links to all the databases `FLAMELETS_DTB_*` of the case:
`database_path` of `networks_params.yaml` chooses the training database), each tested with `nn_testing.yaml`, and the summary of the tests
over the seeds in `RUNS/seed_study_summary.yaml` (`python seed_study_summary.py [runs folder]` to write it again).
The tests of each run use `NB_TEST_RANKS` MPI ranks (8): load the MPI modules before `sbatch`.
`sbatch ann_training_multi_cpu.sh` runs the same seed study on one CPU node: each run is trained with `NB_CPUS_PER_RUN`
threads (8) and tested on `NB_CPUS_PER_RUN` MPI ranks.
`sbatch seed_study_testing.sh [runs folder]` runs the tests and the summary again on trained runs (e.g. tests killed
by lack of memory), without training.
