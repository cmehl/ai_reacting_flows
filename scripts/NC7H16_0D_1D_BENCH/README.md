# n-heptane/air benchmark: 0D ignition and 1D premixed flames

Same benchmark as `NH3_0D_1D_BENCH`, for NC7H16/air at 1 atm with the mechanism of Polimi (CRECK) without argon (`mech_C7H16_polimi_noAr.yaml`, 105 species: the generation handles only C, H, O and N species, argon only had third-body efficiencies), and a time step of 1e-6 s:
- 0D constant-pressure ignition: 400 reactors, $\phi$ in [0.5, 1.5], $T_0$ in [1200, 1600] K;
- 1D freely propagating premixed flames: 80 flames, $T_0$ = 300 K, $\phi$ in [0.6, 1.5].

Each 0D reactor ends when its temperature is within 2 K of the HP equilibrium (`T_eq_tolerance`) and changes by less
than 1e-3 K over a time step (`dT_tolerance`), or at 10 ms (reached after at most 3.5 ms in the corners of the range).
The kinetic steady state of each reactor is added 100 times (`steady_state_points`), so that the end of the
trajectories is in the database. The progress variable is $Y_{CO2} + Y_{CO} + Y_{H2O}$.

Two databases, with the same reactors and flames (sampling with a fixed seed), so the same test cases:
- `dtb_params_flmts.yaml`: `FLAMELETS_DTB_NC7H16_0D_1D_BENCH/`;
- `dtb_params_flmts_aug.yaml`: `FLAMELETS_DTB_NC7H16_0D_1D_BENCH_AUG/`, with HFRD augmentation (`augment_dataset: True`).

20 % of the cases of each type are set aside by the generation (`sim_test_0D.csv`, `sim_test_1D_prem.csv`) and are
the test cases of `nn_testing.yaml`, which ends the 0D cases as the generation. The learning databases are `dtb` of
each folder (`dtb_processing.yaml`, `dtb_processing_aug.yaml`): 3 k-means clusters, N2 inert (no N chemistry in the
mechanism, `with_N_chemistry: false`), threshold 1e-10 as `H2_0D_1D_BENCH`. The networks are 150-150-100 MLPs (GELU)
trained as in `NH3_0D_1D_BENCH` (5000 epochs). The tests use the element correction `yk_renormalization: 3`. The model
is written in `MODELS/MODEL_<model_name_suffix>/`.

# Usage

After installing the package (see the main `README.md`), replace `X` with the number of cores:

```bash
mpirun -n X python -m mpi4py generate_0D_dtb.py                              # FLAMELETS_DTB_NC7H16_0D_1D_BENCH
mpirun -n X python -m mpi4py generate_0D_dtb.py dtb_params_flmts_aug.yaml    # FLAMELETS_DTB_NC7H16_0D_1D_BENCH_AUG
python dtb_processing.py
python dtb_processing.py dtb_processing_aug.yaml
python ann_model_learning.py
mpirun -n X python ann_model_testing.py
```

`networks_params.yaml` trains on `FLAMELETS_DTB_NC7H16_0D_1D_BENCH/dtb`: set `database_path` to
`FLAMELETS_DTB_NC7H16_0D_1D_BENCH_AUG/dtb` for the augmented database. The test cases of `nn_testing.yaml` are read from
the first folder (identical in both).

On orion: `sbatch generate_dtb.sg [inputs file]` generates a database on 64 cores; the training can be submitted with
`sbatch ann_training_gpu.sh` (one GPU) or `ann_training_cpu.sh`. `sbatch ann_training_multi_gpu.sh` runs a seed
study: the training of `networks_params.yaml` with each seed of its list `SEEDS`, one run per GPU in `RUNS/seed_<s>/`
(with links to all the databases `FLAMELETS_DTB_*` of the case), each tested with `nn_testing.yaml` on
`NB_TEST_RANKS` MPI ranks, and the summary of the tests over the seeds in `RUNS/seed_study_summary.yaml`
(`python seed_study_summary.py [runs folder]` to write it again). `sbatch ann_training_multi_cpu.sh` runs the same
seed study on one CPU node: each run is trained with `NB_CPUS_PER_RUN` threads (8) and tested on `NB_CPUS_PER_RUN`
MPI ranks. Load the MPI modules before `sbatch`.
`sbatch seed_study_testing.sh [runs folder]` runs the tests and the summary again on trained runs, without training.
