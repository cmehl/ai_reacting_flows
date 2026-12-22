[![DOI](https://zenodo.org/badge/531591043.svg)](https://zenodo.org/badge/latestdoi/531591043)

AI FOR REACTING FLOWS (ARF)
===========================

The project *ai_for_reacting_flows* is a tool enabling to replace complex chemical kinetics calculations in a CFD code by a machine learning model. The idea is that typical exact solvers used to resolve such problems (such as [CVODE](https://computing.llnl.gov/projects/sundials/cvode)) are very expensive. Using fitted models, such as Artificial Neural Networks (ANN), enables to speed-up calculations by a significant factor. 

This package features the following functionalities:

+ A module to build databases from stochastic reactors or canonical flames (0-D ignition and pyrolysis reactors, 1-D premixed and diffusion flames)

+ A module to generate machine learning models to advance the chemical state of a mixture

The models and algorithms (mixing model, element conservation, error metrics) are detailed in [docs/theory.md](docs/theory.md), and the MPI parallelism in [docs/mpi.md](docs/mpi.md).


# Package installation

The project itself must be installed as a package, which can be done by going in the root folder and using the following command:

```
python -m pip install -e .
```

Additional details on how to install a home-made package can be found [here](https://realpython.com/python-import/#create-and-install-a-local-package).

In order to run the database generation, an MPI distribution is also necessary. In the current version of the code, the preconized version is OpenMPI/4.1.1.

# Articles

Scripts required to reproduce studies conducted with ARF are gathered in the `articles` folder. A list of the articles is provided in the README file within that folder.

# Notebooks

Notebooks used as examples are in the "notebooks" folder. They are versionned in Git as .py files to ease their tracking. To create notebooks from the .py file, simply prompt the following command from the root folder:

```
jupytext --to notebook notebooks/*.py
```

Note 1: these .py files are in a format where cells can be executed by some IDE (VScode for instance).
Note 2: if you want to commit modifications from your work on some notebooks, you can use:
```
jupytext --set-formats ipynb,py:percent notebooks/*.ipynb
```

# Workflow

Each case is a folder `scripts/<CASE>/` containing YAML inputs and short launcher scripts. All steps are run from inside this folder, as each step reads its YAML from the current directory and finds the results of the previous steps there:

```
mpirun -n X python generate_stoch_dtb.py   # 1. database generation      (dtb_params.yaml)
python dtb_processing.py                   # 2. learning database        (dtb_processing.yaml)
python ann_model_learning.py               # 3. training                 (networks_params.yaml)
mpirun -n X python ann_model_testing.py    # 4. testing on simple cases  (nn_testing.yaml)
```

On a cluster, `mpirun -n X python -m mpi4py <script>` stops all ranks if one raises an exception; with `python <script>`, the other ranks wait until the job time limit ([MPI](docs/mpi.md)).

## 1. Database generation

+ **Stochastic reactors**: 0-D stochastic particles following [Wan *et al.*](https://www.sciencedirect.com/science/article/pii/S0010218020302170). Each particle is a chemical state; particles mix (CURL, CURL_MODIFIED, CURL_MODIFIED_DD (work in progress), EMST_SIMPLIFIED or EMST_POPE models, see [theory](docs/theory.md#emst-mixing-model-emst_pope)) to mimic diffusion. By default the reactor is closed; with `residence_time`, particles are renewed to their inlet state, so that fresh gases keep mixing with hot products (example: `scripts/H2_IGN_KERNEL_RESIDENCE_TIME`). `generate_stochastic_database(comm, params_file)` reads another inputs file if given (copied as `dtb_params.yaml` in the database folder), e.g. `mpirun -n X python generate_stoch_dtb.py dtb_params_ann.yaml` in `scripts/H2_IGN_KERNEL` (ANN chemistry).
+ **Canonical flames**: 0-D ignition and pyrolysis reactors, 1-D premixed and 1-D diffusion flames, launched with `generate_0D_dtb.py` and `dtb_params_flmts.yaml`. `generate_flmts_database(comm, params_file)` reads another inputs file if given (copied as `dtb_params_flmts.yaml` in the database folder), to keep several databases of one case (example: `scripts/NH3_0D_1D_BENCH`, with and without augmentation). The benchmarks of 0-D ignition and 1-D premixed flames at 1 atm, with the same inputs, are `scripts/H2_0D_1D_BENCH`, `NH3_0D_1D_BENCH`, `C2H5OH_0D_1D_BENCH` and `NC7H16_0D_1D_BENCH`. The step `dt` of a database state whose integration fails (CVODE, e.g. cold inlet states of 1-D flames with radical traces, n-heptane) is computed again with an absolute tolerance of 1e-20.
+ **Multiple time steps** (optional): `generate_multi_dt.py` re-integrates the database states with several $dt$, so that $dt$ becomes a network input. With `time_step_type: rollout`, it instead computes the states after 1, 2, ..., $n$ steps of constant $dt$, for [rollout training](docs/theory.md#rollout-training) (example: `scripts/H2_IGN_KERNEL_ROLLOUT`).
+ **Merging of databases** (optional): `merge_databases.py` (`databases_processing/merge_databases.py`, `dtb_merging.yaml`) copies the `X`/`Y` pairs of several solution files (stochastic, canonical flames or already merged) into `MERGED_DTB_<suffix>/<dtb_file>`, one iteration after the other (`all_states` is not copied). The merged database is then read like a stochastic one, with `database_type: merged` in processing and `dtb_type = "merged"` in multi-dt generation (example: `scripts/H2_MERGING_EXAMPLE`). Merge before the multi-dt generation: multi-dt files cannot be merged. The time steps of the inputs are not checked: they must be the same, unless a multi-dt database is generated from the merged one. The columns (mechanism, species order) and `pv_species` must be the same. `Prog_var` is not defined the same way by the two generators, even with the same `pv_species`: for stochastic reactors, $Y_{c,u}$ is the one of the inlet of the particle and $Y_{c,eq}$ the equilibrium of its current (mixed) state; for canonical flames, both are those of the initial mixture of each simulated case. A merged database mixes both definitions (it matters for `undersample_HRR` with `keep_low_c` and for clustering on `progvar`).

**Warning:** an existing `STOCH_DTB_<suffix>` folder (`FLAMELETS_DTB_<suffix>`, `MERGED_DTB_<suffix>`) is deleted when relaunching generation (merging).

With MPI, the chemistry and the derived variables (progress variable, which needs an equilibrium, mixture fraction, equivalence ratio, HRR) are computed by each rank on its share of the particles, dealt in turn (round-robin: rank $r$ of $N$ takes particles $r$, $r+N$, $r+2N$, ...), so that the particles of an inlet (e.g. the hot ones, the only ones reacting at first) are spread over all ranks; mixing and writing are done by rank 0. Each rank keeps its own copy of the particles, and only the attributes that change are exchanged, as arrays of floats (`Allgatherv` after each distributed step, `Bcast` after mixing). The exchanges are detailed in [docs/mpi.md](docs/mpi.md).

**Warning:** a particle attribute that starts changing during the simulation (e.g. in a new mixing model) must be added to `EXCHANGED_SCALARS` or `EXCHANGED_ARRAYS` at the top of `particles_cloud.py`. Otherwise the other ranks keep its old value, without any error (test 19, 1 against 2 ranks, only detects it if the attribute changes what is written in `solutions.h5`). Attributes used only by rank 0 (e.g. `Le_k` of `CURL_MODIFIED_DD`, used in mixing) need not be exchanged.

Generated files:

```
STOCH_DTB_<suffix>/                 (FLAMELETS_DTB_<suffix>/ for canonical flames)
├── solutions.h5                    one group ITERATION_<n> per time step
├── <new_file_name>.h5              multi-dt database (optional)
├── dtb_params.yaml, <mechanism>    copies of the inputs
├── generation.log                  what rank 0 prints during the run (stochastic reactors only)
├── pairs_list.pkl                  mixing pairs, one array per time step (+ CURL_rate_list.pkl for
│                                   CURL_MODIFIED: one random mixing extent per pair);
│                                   reused with read_mixing: true if copied to the case folder
└── statistics/                     temperature statistics plots
```

In `solutions.h5`, each group `ITERATION_<n>` contains:

+ `all_states`: state of all active particles: `Temperature` [K], `Pressure` [Pa], species mass fractions $Y_k$, `Mix_frac`, `Equiv_ratio`, `Prog_var`, `HRR` [W/m³], `Time` [s], `Particle_number`, `Inlet_number`, atomic mass fractions `Y_C`, `Y_H`, `Y_O`, `Y_N`, `Mass`, `Age` [s] (time since the particle entered the reactor, reset to 0 at renewal).
+ `X` and `Y` (if `build_ml_dtb: true`): states before and after the chemistry step $dt$ (`Temperature`, `Pressure`, $Y_k$, `Prog_var`, `HRR`). These are the ML input/output pairs. With `augment_dataset: true`, randomly perturbed states (HFRD) are appended after the simulated pairs (`Prog_var` and `HRR` of their `Y` set to -1).

Column names are stored in the `cols` attribute of each dataset. For canonical flames, the file has a single group `ITERATION_00000` with `X` and `Y`, and the simulated cases are listed in `sim_train_*.csv` / `sim_test_*.csv`. The multi-dt file has one group per MPI rank with `X`, `Y` (one set of outputs per $dt$) and `DT` (the $dt$ values [s]).

Post-processing of a stochastic database is shown in `post_processing_stoch_reac.py`. `StochDatabase.plot_age_time` plots the mean and standard deviation of `Age` over time, with `residence_time` as a dashed line.

Stochastic reactors databases, e.g. with CVODE (reference) and ANN chemistry with several models, are compared with a reference by `compare_stoch_databases` of `stochastic_reactors_data_gen/compare_databases.py` (example: `scripts/H2_IGN_KERNEL/compare_stoch_reac.py`, inputs in `compare_stoch_reac.yaml`: `databases`, a list of `folder` and `label`, reference first, then any number of databases; `variables` (temperature and species), `nb_bins_progvar`, `save_folder`). All the databases are on each plot. From `all_states` of each iteration, means mass-weighted over the active particles:

1. particle-wise errors: RMS and maximum over the particles of the difference with the reference at each iteration (`particle_error_<var>.png`). Only meaningful if the runs have the same mixing: copy `pairs_list.pkl` and `CURL_rate_list.pkl` of the reference to the case folder and run the other databases with `read_mixing: true`, so that the chemistry is the only difference;
2. mean curves (`mean_<var>.png`) and their errors: for the temperature $\lVert \bar T - \bar T_{ref} \rVert / \lVert \bar T_{ref} - \bar T_{ref}(0) \rVert$ (relative to the temperature rise), for the species $\mathrm{rms}(\bar Y_k - \bar Y_{k,ref}) / \max \bar Y_{k,ref}$;
3. conditional means on the progress variable $\langle \cdot \mid c \rangle$ over all iterations (`conditional_<var>.png`);
4. element conservation: relative difference of the mean element mass fractions `Y_C`, `Y_H`, `Y_O`, `Y_N` with the reference (`element_drift_<element>.png`).

The numbers of 1, 2 and 4 are written in `errors.yaml`, one block per label.

The `EMST_POPE` mixing model (Subramaniam & Pope, with an age property of the particles) is described in [theory: EMST mixing model](docs/theory.md#emst-mixing-model-emst_pope).

## 2. Learning database

The class `LearningDatabase` builds the training data: temperature threshold, undersampling based on the heat release rate, transformation (log or Box-Cox), output as $Y_k(t+dt)-Y_k(t)$ if `output_omegas: true`, clustering (k-means or progress variable), train/validation split (by state: with multiple dt, the rows of one state, one per dt, are in the same set; `train_val_split.py`) and standardization. The transforms and the network and k-means features are defined once in `tools/transforms.py`, shared by processing, training and inference.

The script `dtb_processing.py` creates a `LearningDatabase` (which reads `dtb_processing.yaml` and the h5 database; `LearningDatabase(params_file)` reads another inputs file, copied as `dtb_processing.yaml` in the learning database) and calls its methods. Typical order:

```python
database = LearningDatabase()
database.apply_temperature_threshold()                     # 1. filtering
database.undersample_2D("PC1", "PC2", min_count=300)       # 2. undersampling (optional)
database.clusterize_dataset()                              # 3. clustering (optional)
database.process_database(plot_distributions=True,         # 4. writing training_data.h5 (always last)
                          distribution_species=["Temperature", "H2O"])
```

Variables passed to the methods are columns of the database (`Temperature`, species names, `HRR`, `Prog_var`) or `PC1`/`PC2`, the first two principal components of the standardized (T, $Y_k$) states (computed automatically when needed).

Data manipulation:

| Method | Description |
|--------|-------------|
| `apply_temperature_threshold()` | Remove states below `T_threshold`. Must be called before clustering |
| `skip_inactive_points(dt=None, scatter_vars=None)` | Remove the inactive states, whose chemistry over `dt` [s] is negligible (fresh gas, equilibrium), which a CFD code skipping them never sends to the ANN: criterion `log` of OneDCombustion (see [theory](docs/theory.md#inactive-states-skip_inactive)). `dt`: time step of a single-dt database; multi-dt: not given, a point is removed if inactive at its largest dt. `scatter_vars`: optional `[var1, var2]`, scatter plot of the kept and removed points (`inactive_points_<var1>_<var2>.png` in the learning database folder). Must be called before clustering |
| `undersample_HRR(var1, var2, hrr_func, keep_low_c, n_samples, n_bins=100)` | Draw `n_samples` points, with a probability favouring bins of the (`var1`, `var2`) space with high HRR. `hrr_func` is applied to the normalized HRR in [0, 1] (e.g. `1 + 5x`). If `keep_low_c`, points with `Prog_var < 0.2` and `T > 1000 K` are kept (needed for ignition). Kept for reproducibility: the linear interpolation of the probabilities between bin centers gives a zero probability to the points of the outer half-bins (fresh and burnt gases) and mixes neighbouring bins; prefer `undersample_HRR_bins` |
| `undersample_HRR_bins(var1, var2, hrr_func, keep_low_c, n_samples, n_bins=100)` | Same as `undersample_HRR`, without interpolation: the probability of a point is the mean of `hrr_func` over its bin divided by the number of points of the bin, so the expected share of a bin in the sample is proportional to its mean of `hrr_func` (same number of points per bin if `hrr_func` is constant). No plot |
| `undersample_Omega_bins(var1, var2, omega_func, n_samples, n_bins=100)` | Same as `undersample_HRR_bins` with $\Omega$ [-] (see `undersample_Omega`) instead of the HRR: the probability of a point is the mean of `omega_func(Omega)` over its bin divided by the number of points of the bin. $\Omega$ is not normalized (already in units of $\sigma_k$, e.g. `omega_func = lambda x: 1 + x`). No `keep_low_c`: $\Omega$ is not small in the induction phase of ignition. Not for multi-dt databases |
| `undersample_1D(var, min_count=1)` | Bin `var` and keep the same number of points in each bin (the size of the smallest bin with at least `min_count` points). Bins with fewer than `min_count` points are kept entirely |
| `undersample_2D(var1, var2, min_count=1)` | Same in 2D |
| `undersample_Omega(Omega_min, min_count=1)` | `undersample_1D` on $\log_{10}\Omega$, $\Omega^2 = \sum_k (\hat\omega_k/\sigma_k)^2$ the norm of the increments of the species (transform of the outputs) scaled by their standard deviations over the database: the same quantity as the [loss weights](docs/theory.md#loss-weighting). All magnitudes of the increments, from the ignition to the burnt gases, get the same number of points; $\Omega$ below `Omega_min` [-] (equilibrium, solver noise) are in the first bin. Not for multi-dt databases. Example: `scripts/H2_IGN_KERNEL_WEIGHTED_LOSS` |
| `clusterize_dataset(c_bounds=None)` | Split the data in `nb_clusters` clusters. `kmeans`: k-means on the transformed and standardized states. `progvar`: clusters bounded by the progress variable values `c_bounds` (list of `nb_clusters + 1` values from 0 to 1; the progress variable is clipped to [0, 1]) |
| `process_database(plot_distributions=False, distribution_species=[])` | Transform, split and standardize each cluster, write `training_data.h5` and statistics, and call `print_output_std`. Optionally plot train/validation distributions of `distribution_species` |
| `print_output_std()` | Information, in each cluster: standard deviations $\sigma_k$ of the transformed mass fractions at $t+dt$ (`sigma_Y`, outputs with `output_omegas: false`) and of their increments over the step (`sigma_dY`, `output_omegas: true`), whatever `output_omegas`, with the shares [%] of the weights $1/\sigma_k^2$ of the species in the MSE loss. All the points of the cluster, before the train/validation split. Printed and written to `output_std.txt` in the learning database folder |

Visualization:

| Method | Description |
|--------|-------------|
| `density_scatter(var_x, var_y)` | Scatter plot colored by point density |
| `compare_resampled_pdfs(var)` | PDF of `var` before and after the last undersampling or `skip_inactive_points` (`comparison_distribution.png` in the `<type>_DTB_<suffix>` folder, overwritten at each call) |
| `plot_pdf_var(var)` | PDF of `var` |
| `scatter_Omega_progvar(max_points=50000)` | Scatter plot of $\log_{10}\Omega$ (norm of the scaled increments, see `undersample_Omega`) versus `Prog_var`, colored by temperature, in `Omega_vs_progvar.png` (`_resampled` after an undersampling), in the database folder. Not for multi-dt databases |
| `pdf_Omega(n_bins=100)` | PDFs of $\Omega$ (logarithmic density axis) and of $\log_{10}\Omega$ on all points of the current database, in `Omega_pdf.png` and `log10_Omega_pdf.png` (`_resampled` after an undersampling), in the database folder. Not for multi-dt databases |
| `visualize_clusters(var1, var2)` | Scatter plot colored by cluster |
| `print_data_size()` | Number of points in each cluster |

Generated files:

```
STOCH_DTB_<suffix>/
├── resampling_analysis.png               distributions before/after undersampling
└── <database_name>/
    ├── training_data.h5                  training data, one group CLUSTER_<i> per cluster
    ├── kmeans_model.pkl, Xscaler_kmeans.pkl,
    │   kmeans_norm.dat, km_centroids.dat  k-means clustering (c_bounds.pkl for progress variable)
    ├── dtb_statistics_report_<i>.txt     statistics of the training inputs (scaling, tails) and progress variable of each cluster
    ├── distrib_<species>_*.png           train/validation distributions (optional)
    └── dtb_processing.yaml, mech_detailed.yaml
```

In `training_data.h5`, each group `CLUSTER_<i>` contains:

+ `X_train`, `X_val`: inputs (`Temperature`, $Y_k$, and $dt$ for multi-dt), transformed and standardized. Columns end with `_X`.
+ `Y_train`, `Y_val`: outputs ($Y_k$ or their differences), transformed and standardized. Columns end with `_Y`.
+ `Xscaler`, `Yscaler`: mean and variance of each column, used for standardization.
+ `Prog_var_val`: progress variable [-] of the validation points (plots of the share of the loss per bin of progress variable at training; databases processed before it was stored have no such plot).
+ With `rollout: true`, `Y_rollout_train`, `Y_rollout_val`: mass fractions after each step, transformed but not scaled nor as differences, shape (points, `rollout_steps`, species), and `Y_N2_train`, `Y_N2_val`: N2 mass fraction at $t$ [-] (0 if N2 is predicted). `Y_train`, `Y_val` remain the outputs of the first step.

`Pressure`, `HRR` and `Prog_var` (except `Prog_var_val`) are not kept as inputs, nor `N2` unless `with_N_chemistry: true`.

The processing parameters are stored as attributes of `training_data.h5` (`dt_var`, `rollout`, `fuel`, transforms, `threshold`, `lambda_bct`, `output_omegas`, `with_N_chemistry`, `log_excluded_species`, clustering, number of clusters, `pv_species`). Training and testing read them there, and use the mechanism copy `mech_detailed.yaml`, so the YAML files of database processing and generation are not read again. Databases processed before this was introduced are still read through their YAML files.

## 3. ANN model generation

The class `NN_manager` (PyTorch) trains one network per cluster (MLP or DeepONet) to find $Y_k(t+dt)=ANN(T(t), Y_k(t))$. GPU is used if available. A learning database processed with `rollout: true` is trained on chains of predictions: see [rollout training](docs/theory.md#rollout-training).

Generated files:

```
nn_training_<timestamp>.log               training log (in the case folder)
MODELS/MODEL_<suffix>/
├── cluster<i>_model.pth                  PyTorch model
├── cluster<i>_model.h5                   weights and biases per layer (kernel:0, bias:0), for use outside PyTorch
│                                         (PerSpeciesMLP: one group species_<i> per output, with the layers of its MLP)
├── norm_param_X_cluster<i>.dat           mean and variance of inputs
├── norm_param_Y_cluster<i>.dat           mean and variance of outputs
├── nnice_model.h5                        everything NNICE needs, in one file (see below)
├── kmeans_model.pkl, ...                 copy of the clustering files
├── networks_params.yaml, <mechanism>     copies of the inputs
└── training/cluster_<i>/                 loss.png, mass_conservation.png, elements_conservation.png, Omega_*_<epoch>.png, shares/ (Omega_loss_share, loss_share_progvar, gradient_*: <name>_<epoch>.png) (see omega_diagnostics_epochs)
                                          (rollout: rollout_val_loss_per_step.csv, validation loss of each step with the best model)
```

`nnice_model.h5` describes the model for NNICE, the C++ inference of the networks in CFD codes, in a single self-describing file (`format_version` 1): the networks and scalers (mean, std) of each cluster, the species and inputs in order, the transforms (`log_transform_X/Y`, `threshold`, `lambda_bct`, `log_excluded_species`, `output_omegas`, `dt_var`), the clustering (k-means centroids and scaler, or progress variable bounds, as arrays), and reference values of the chemistry step of `NNInference` on a few states of the validation data (`/check`: inputs before and after scaling, network outputs, $Y_k(t+dt)$, clusters), to check the implementation in the CFD code. The layout is described in `ann_model_generation/nnice_export.py`. A DeepONet is exported as its `branch`, `trunk` (and `shift`) networks with `n_neurons`. It is written at the end of training; for an existing model folder:

```bash
python -m ai_reacting_flows.ann_model_generation.nnice_export MODELS/MODEL_<suffix> [run_folder]
```

## 4. Model testing

The class `NNTesting` compares the ANN to CVODE on:

+ 0-D homogeneous ignition or pyrolysis
+ 1-D premixed flame reaction rates
+ 1-D counterflow diffusion flame reaction rates
+ the validation dataset (scatter plots, and maps of the bias and scatter of the errors per species)

The script `ann_model_testing.py` reads `nn_testing.yaml` and runs the selected series of cases (`NNTesting.run_testing`): for each case type, all combinations of the parameters given as lists (e.g. several `phi` and `T0`). The cases are independent: with `mpirun -n X`, the cases of each series are shared between the X ranks, and rank 0 writes the summaries, then runs the validation set and the speed-up benchmark ([MPI](docs/mpi.md#testing)). Each rank then uses 1 torch thread if `torch_threads` is not given, and writes its own log file (`nn_testing_<time stamp>_rank<r>.log`, rank 0 without suffix). The CPU times and speed-ups of the cases are measured with the other ranks running: with more ranks than free cores, they are not representative. The plots have a seaborn style for papers (`set_paper_style` of `NN_testing_plots.py`: white background, ticks, colorblind palette, PNG at 400 dpi). Outputs are written in `TESTING_<models_folder>/`:

```
TESTING_<models_folder>/
├── nn_testing.yaml                       copy of the inputs
├── <case type>_<parameters>/             plots of each case (if plots: true), floats with 4 significant digits except the pressure, without the numerical parameters (max_simulation_time, tolerances, stability_factor, cvode_initial_steps)
├── summary_<case type>.yaml              errors of each case, mean and std over the series, failed cases
├── simulation_errors_<case type>.csv     one row per case: parameters and errors
├── simulation_errors_<case type>_by_dt.csv   E(dt), std and number of simulations per dt, mean E_<variable> and speed-up
├── simulation_errors_<case type>_by_dt.png   E(dt) with std bars, and box plot of E_i per dt
├── simulation_errors_<case type>_by_variable.png   mean E_<variable> of T and each network species, per dt
├── simulation_errors_<case type>_T_phi.png   E_sim of each case in the (T0, phi) plane per dt, failed cases as crosses (0D ignition, 1D premixed)
├── simulation_errors_<case type>_by_cluster.csv   errors per cluster and dt (cluster -1: no chemistry, -2: CVODE)
├── speedup_benchmark.csv                 speed-up of the ANN on batches of states
├── plots_validation/                     scatter plots of validation errors, and a priori check of the hybrid
│                                         criteria (hybrid_e_sum.png, hybrid_e_elements.png)
├── validation_error_maps/                bias_, scatter_ and bias_fraction_<species>.png: errors of the network outputs on the
│                                         validation points in bins of (c, log10 Y_k(t)), species of spec_to_plot
└── nn_testing_<timestamp>.log
```

Errors: 0-D cases give the simulation error $\mathcal{E}_i$ (`E_sim`), the error on the final temperature [%], and for ignition the ignition delays (time at which $T$ exceeds $T_0 + 200$ K) and their error [%]; 1-D flames give an a priori simulation error $\mathcal{E}_i$ (`E_sim`) and the L2 error of the reaction rates of `spec_to_plot`. All cases also give the numbers of ANN and CVODE calls, and the speed-up `speedup` = `time_cvode` / `time_ann`, ratio of the CPU times [s] of the chemistry steps (CVODE integration; ANN clustering, network and CVODE fallback of the hybrid mode; the progress variable computation, which needs an equilibrium, and the diagnostics are not counted). As in a CFD code, CVODE is restarted from a new reactor at each time step (also in 0-D). The ANN advances one state per call, without batching, after an untimed warm-up call on the initial mixture (initialization of the networks and k-means, without element correction: its prediction is not used), so this speed-up is a lower bound of what a CFD code with batched calls would get: see the benchmark below. 0-D cases also give the drift after equilibrium: the ANN alone and CVODE are continued for `stability_factor` times the number of steps, and `T_drift` [K] is the maximum deviation of the temperature over these steps from the ANN temperature at the end of the simulation. With `drift_species`, `Y_drift_<species>_percent` [%] is the maximum difference ANN − CVODE of each of these species, in % of its CVODE mass fraction at the end of the simulation (e.g. `NO`, whose slow formation goes on in burnt gases). Their temperature is also plotted until the end of these steps, ANN and CVODE continued, with the equilibrium (HP) temperature (`Temperature_stability.png` in the folder of the case, if `plots: true`), and the mass fractions of `drift_species` (`Y<species>_stability.png`). The plots of a 0-D case also give the changes per step $\ln T(t+dt) - \ln T(t)$ (`log_changes/dlnT.png`) and $\ln Y_k(t+dt) - \ln Y_k(t)$ of `spec_to_plot` (`log_changes/dlnY<species>.png`), CVODE and ANN (until the end of the stability steps), on a symmetric log scale: they show whether the ANN follows the small changes of the burnt gases, which are smaller than its error if it only learns the large changes of the ignition. 0-D cases (versus time, ANN until the end of the stability steps) and 1-D flames (versus position, one step from each point) also plot $\log_{10}\Omega$ (`log10_Omega.png`), the norm of the scaled increments of each step used by the [loss weights](docs/theory.md#loss-weighting), CVODE and ANN, with the floor $\varepsilon$ of the weights of the model if it was trained with weights. The $\sigma_k$ are those of the cluster of the state before each step. A network that does not stay at equilibrium would make burnt gases drift in a CFD code. Each case also plots the cluster of the network of each step (0-D, until equilibrium) or grid point (1-D), with the temperature (`clusters.png`): `none` (-1) where no chemistry is solved (1-D points below `T_threshold`, states skipped by `skip_inactive`), `CVODE` (-2) where CVODE does the step (`cvode_initial_steps`, fallback of the hybrid model).

The validation error maps (`validation_error_maps/`, with the validation set) show where in composition space the network is wrong, for each species $k$ of `spec_to_plot` predicted by the network. The error of a validation point is that of the raw network output (before the element projection) in transformed units, $e_k = (\hat y_k - y_k)\,\sigma_k$, with $\hat y_k$ and $y_k$ the scaled output and target and $\sigma_k$ the standard deviation of the output scaler of its cluster: an error on the increment of the transformed $Y_k$ (e.g. $\log Y_k$) over $dt$ with `output_omegas: true`, on the transformed $Y_k(t+dt)$ otherwise; $e_k > 0$ means $Y_k(t+dt)$ too high. The points are binned in hexagons of the plane ($c$, $\log_{10} Y_k(t)$), with $c$ the progress variable of the points (`Prog_var_val` of `training_data.h5`; $T$ [K] for databases processed before it was stored), bins of at least 10 points. `bias_<species>.png` gives the mean of $e_k$ over each bin (diverging colors: systematic error, which builds up step after step, e.g. drift of burnt gases at $c \approx 1$), `scatter_<species>.png` its standard deviation (log colors: error that averages out); bias$^2$ + scatter$^2$ = RMS$^2$ is the mean squared error of the bin. `bias_fraction_<species>.png` gives bias / RMS in $[-1, 1]$ (fixed colors, comparable between species and models): $\pm 1$ for an error all bias, 0 for a random error, its square being the share of the MSE of the bin due to the bias; it does not give the size of the error (read it with the bias map), and as a random error gives $|$bias / RMS$| \sim 1/\sqrt{N_b}$ by chance, its bins have at least 50 points. With augmented flamelet databases, a perturbed state has the $c$ of its flamelet state: the spread in $Y_k$ at a given $c$ is the perturbation around the flamelets.

`E_sim` is the normalized simulation error of Mehl & Aubagnac (eq. 6), per case, per `dt`, per variable and per cluster ([theory: simulation error](docs/theory.md#simulation-error)). Its tables and plots are listed above. Each 0-D simulation stops when the CVODE temperature is within `T_eq_tolerance` of the equilibrium (HP) temperature of the initial mixture and changes by less than `dT_tolerance` over a step, and the ANN is run for the same number of steps; `max_simulation_time` only caps the simulations that do not reach equilibrium (`equilibrium_reached: false`). 1-D errors are a priori (one step $dt$ from each grid point in `x_window`).

A case that fails (e.g. the ANN diverges and Cantera cannot set its state) is skipped and the series continues: the number of failed cases is printed at the end of the series and logged (`SERIES_FAILURES`, each failure as `CASE_FAILED` with its parameters and error), and the summary gives `n_failed` and `failed_cases`. A 0-D case that fails only during its stability steps after equilibrium (`stability_factor`) is not failed: its errors until equilibrium are kept, its drifts (`T_drift`, `Y_drift_<species>_percent`) are empty, and it is counted in `n_unstable` of the summary (parameters and error in `unstable_cases`, logged as `CASE_UNSTABLE`). For 0-D cases, the summary also gives the number of failed cases per cluster of the network of their last ANN step (`n_failed_per_cluster`, `none` for a failure before the first ANN step), and each failed case its `cluster`. Means and tables are over the cases that ran. With `plots: true`, a failed 0-D case plots its temperature until the failure, CVODE and ANN (stability steps included), with the cluster of each ANN step in transparent grey on a second axis and the error as title (`Temperature_failed.png` in the folder of the case followed by `_FAILED`): the y-axis is the CVODE range with a margin of 20 % (at least 50 K), so that the diverging temperatures leave the frame.

### Seed studies

The result of a training depends on its random numbers (initial weights, order of the batches): two trainings with the same inputs can differ by a factor of 5 on the mean `E_sim` of the 0D tests of `H2_0D_1D_BENCH`, so training settings are compared over several seeds, not on single runs. `learning.seed` fixes the random numbers of each cluster. `scripts/H2_0D_1D_BENCH/ann_training_multi_gpu.sh` (orion, one node with 4 GPUs, 32 tasks and 64 GB) trains the case with the seeds of its list `SEEDS`, at the same time, in `RUNS/seed_<s>/`, tests each run with `nn_testing.yaml` after its training (`mpirun` on `NB_TEST_RANKS` ranks, 8 by default); `ann_training_multi_cpu.sh` does the same on one CPU node (32 tasks, 64 GB), each run trained with `NB_CPUS_PER_RUN` threads and tested on `NB_CPUS_PER_RUN` ranks (8 by default). Both write the summary of the tests over the seeds (`seed_study.py`, also `python seed_study_summary.py [runs folder]` from the case folder). `sbatch seed_study_testing.sh [runs folder]` runs the tests and the summary again on the trained runs, without training (e.g. after tests killed by lack of memory). Runs without results for a series are listed in `missing_runs` and left out of the values over the runs:

```
RUNS/
├── seed_<s>/                             copies of the inputs (learning.seed = s, models_folder of the run), MODELS/, TESTING_<model>/, training.out, testing.out
└── seed_study_summary.yaml               per series of tests and per run: n_cases, n_failed, n_unstable (0D), median, mean and max over the cases of E_sim,
                                          T_final_error_percent, tau_ign_error_percent, T_drift and Y_drift_<species>_percent (when the series has
                                          them: drift with stability_factor > 0); median, mean, std
                                          (population), min, max over the runs;
                                          missing_runs: runs without results for the series
```

`speedup_benchmark.csv` gives, for each batch size, the ANN time [s], the ANN and CVODE times per state [s] and the speed-up ([theory: speed-up benchmark](docs/theory.md#speed-up-benchmark)).

Single cases can also be run from Python (`test_0D_ignition`, `test_0D_pyrolysis`, `test_1D_premixed`, `test_1D_diffusion`), as in `notebooks/ann_model_testing.py`.

`NNTesting` (`NN_testing.py`) runs the reference and ANN cases; the error metrics are in `NN_testing_metrics.py` and the plots in `NN_testing_plots.py`. The ANN chemistry step itself (clustering, transforms, networks) is in `NN_inference.py` (`NNInference`), shared with the stochastic reactors. The new temperature follows from enthalpy conservation ([theory: temperature update](docs/theory.md#temperature-update-of-the-ann-chemistry-step)), and the predicted mass fractions are corrected to conserve the elements (`yk_renormalization`, [theory: element conservation](docs/theory.md#element-conservation-of-the-ann-mass-fractions-yk_renormalization)).

The stochastic reactors can also be run with the ANN instead of CVODE for the chemistry (`ML_inference_flag: true` in `dtb_params.yaml`), to test the networks in mixing conditions. The model is read from `MODELS/<ML_model_folder>` in the case folder; use another `results_folder_suffix` than the database used for training, as the results folder is overwritten. Example: `scripts/H2_IGN_KERNEL/dtb_params_ann.yaml`, launched with `mpirun -n X python generate_stoch_dtb.py dtb_params_ann.yaml`.

# Input YAML files

Examples of all files can be found in `scripts/<CASE>/`. Units are SI.

## `dtb_params.yaml` (stochastic reactors)

| Key | Description |
|-----|-------------|
| `mech_file` | Path to the Cantera mechanism (`.yaml`). Species must contain only C, H, O and N atoms: an error is raised for inert species such as Ar or He (use e.g. `mech_nh3_noArHe.yaml`) |
| `inlets` | Dict of inlets (see below) |
| `results_folder_suffix` | Results are written in `STOCH_DTB_<suffix>/` |
| `dtb_file` | Name of the output h5 file (e.g. `solutions.h5`) |
| `build_ml_dtb` | If `true`, store `X`/`Y` pairs for ML |
| `augment_dataset` | If `true` (optional, default `false`, needs `build_ml_dtb: true`), at the end of the simulation, add one randomly perturbed state per state `X` of the database (HFRD method of Ding *et al.*, `tools/hfrd.py`, the same as for the [canonical flames](#dtb_params_flmtsyaml-canonical-flames)), with the ranges of all the states of the database. The perturbed state is advanced with Cantera over the $dt$ of its iteration (frozen below `T_threshold`), and the pair is appended to `X` and `Y` of the iteration. Its heat release rate is recomputed, its progress variable is the one of its original state |
| `augment_relaxation_steps` | With `augment_dataset`: number $n$ of time steps of the relaxation of the perturbed states (optional, default `0`: none). A perturbed state is advanced with Cantera over $n\,dt$ of its iteration (frozen below `T_threshold`) and the relaxed state is the input `X` of the pair. The fast species (radicals) go back to their values for the perturbed temperature and major species, which stay displaced. Without relaxation, a perturbed radical relaxes within the $dt$ of the pair: its increment is about the perturbation ($\ln 2 \approx 0.7$ for a factor 2), much larger than those of the simulated states (about 0.04 for H2), and it inflates the output scaler $\sigma_k$ of the training. If CVODE fails on a perturbed state, the relaxation is done again with an absolute tolerance of $10^{-20}$; if it fails again, the perturbed state is dropped (message with its rank and index). Example: `5` |
| `time_step` | Constant $dt$ [s], or dict `{t_start: dt}` to change $dt$ over time (first key must be 0). Write `1.0e-5`, not `1e-5` (read as a string by YAML) |
| `time_max` | End time [s] |
| `automatic_termination` | Stop when temperature variance is low (optional, default `true`; set to `false` with `renewal_start_time`, as the run could stop before renewal starts) |
| `mixing_model` | `CURL`, `CURL_MODIFIED`, `CURL_MODIFIED_DD` (work in progress), `EMST_SIMPLIFIED` (minimum spanning tree on $Y_k$, each edge mixed in turn with the coefficient $\min(dt/\tau, 0.5)$) or `EMST_POPE` (model of Subramaniam & Pope, see [theory](docs/theory.md#emst-mixing-model-emst_pope)) |
| `mixing_time` | Mixing time scale $\tau$ [s] (for `EMST_POPE`, the variance function decays as $\exp(-t/\tau)$) |
| `read_mixing` | If `true`, read mixing pairs from `pairs_list.pkl` in the case folder |
| `T_threshold` | Chemistry is not computed below this temperature [K] |
| `residence_time` | Mean residence time [s] of the particles: each active particle returns to the state of its inlet at this rate, which gives a partially stirred reactor ([theory](docs/theory.md#renewal-of-the-particles-residence_time)). Optional, closed reactor if absent |
| `renewal_start_time` | Time [s] from which particles are renewed, e.g. to keep the ignition transient (optional, default 0) |
| `pv_species` | Species defining the progress variable $c = (Y_c - Y_{c,u})/(Y_{c,eq} - Y_{c,u})$, with $Y_c$ the sum of their mass fractions, $u$ the unburnt mixture and $eq$ the equilibrium (e.g. `[H2O]`) |
| `fuel` | List of fuels (e.g. `[H2]`) |
| `calc_mean_traj` | If `true`, write mean trajectories of each inlet |
| `ML_inference_flag` | If `true`, chemistry is computed with the ANN instead of CVODE (optional keys below are then required) |
| `ML_model_folder` | Model folder in `MODELS/` of the case folder (e.g. `MODEL_H2_POF_2023`). Its mechanism and `pv_species` must be those of this file |
| `ML_yk_renormalization` | Correction of the ANN mass fractions to conserve the elements, as `yk_renormalization` of `nn_testing.yaml` |
| `ML_hybrid_ann_cvode` | Hybrid ANN/CVODE model, as `hybrid_ann_cvode` of `nn_testing.yaml`: particles whose ANN prediction has a conservation error larger than `ML_hybrid_ann_cvode_tol` are advanced with CVODE |
| `ML_hybrid_ann_cvode_tol` | Tolerance on the conservation error [-] (e.g. `2.0e-04`) |

Each inlet has a `type`, a number of particles `nb_particles`, `T` [K], `P` [Pa] and an optional `activation_time` [s] (time at which its particles enter the simulation, default 0; at least one inlet must start at 0). Additional keys depend on the type:

+ `cold_premixed`, `burnt_premixed`: `fuel`, `phi` (equivalence ratio)
+ `fuel`: `fuel`
+ `pure_species`: `species`, mass fractions of the mixture (dict, renormalized to a sum of 1)
+ `burnt_from_flowrates`: `flowrates`, volumetric flowrates of the species of the fresh mixture (dict, only their fractions are used, as mole fractions); the inlet is the equilibrium of this mixture (constant enthalpy and pressure)
+ `air`, `blank`: none

Multi-dt generation (`generate_multi_dt.py`) reads the same file, with the additional keys:

| Key | Description |
|-----|-------------|
| `time_step_type` | `set`: use the $dt$ values listed in `time_step_range`; `random`: draw `nb_dt` values log-uniformly in `time_step_range`; `rollout`: successive steps of constant $dt$ for rollout training |
| `time_step_range` | List of $dt$ [s] (`set`) or `[dt_min, dt_max]` (`random`) |
| `nb_dt` | Number of $dt$ per state (`random` only) |
| `rollout_dt` | Constant $dt$ [s] (`rollout` only) |
| `rollout_steps` | Length of the rollout: number of successive steps (`rollout` only) |
| `new_file_name` | Name of the output h5 file |

## `dtb_params_flmts.yaml` (canonical flames)

| Key | Description |
|-----|-------------|
| `mech_file`, `fuel`, `pv_species`, `results_folder_suffix`, `dtb_file` | Same as above (results in `FLAMELETS_DTB_<suffix>/`) |
| `pressure` | Pressure [Pa] |
| `time_step` | $dt$ [s] between `X` and `Y` |
| `include_zerod`, `include_oned_prem`, `include_oned_diff` | Which canonical cases to compute |
| `include_zerod_pyro` | If `true`, also compute 0-D reactors of pure fuel (pyrolysis, as the `0D_pyrolysis` tests), reactor type 3 (optional, default `false`) |
| `zerod_params` | `phi_bounds`, `T0_bounds` [K], `n_samples`, `max_sim_time` [s], `solve_mode` (`dt_cfd`: constant $dt$, `dt_cvode`: CVODE internal steps), `cvode_stride` (`dt_cvode` only: one CVODE step out of `cvode_stride` is stored, optional, default 1), `T_eq_tolerance` [K] (a simulation ends when its temperature is within `T_eq_tolerance` of the HP equilibrium temperature and changes by less than `T_eq_tolerance` over `time_step`, as `T_eq_tolerance` of the 0D tests: a rich mixture crosses the equilibrium temperature on the ignition front, before its overshoot; optional, default: when the distance of $(X_k, T)$ to equilibrium is below 0.5 % of its norm, about 14 K at 2800 K. `max_sim_time` caps both), `dT_tolerance` [K] (with `T_eq_tolerance`: tolerance on the change of temperature over `time_step`, optional, default `T_eq_tolerance`; with a few K, stoichiometric and rich mixtures end while cooling down through the equilibrium temperature, about 1e-3 K ends them at rest), `skip_initial_state` (optional, default `false`: if `true`, the initial mixture of each reactor is not stored, as its step, with radicals rising from zero, is an outlier of the database; use `cvode_initial_steps: 1` in the 0D tests), `steady_state_points` (optional, default 0: number of copies of the kinetic steady state of each reactor added to its states. The trajectories stop before it (`T_eq_tolerance`, `max_sim_time`), so a longer simulation, such as a test or a CFD run, goes beyond the stored states: with the steady state, it stays between known states. The reactor is continued to its steady state after the end of its trajectory (`advance_to_steady_state` of Cantera): it is the end of the CVODE trajectory, which differs from the HP equilibrium with a mechanism of irreversible forward/backward reactions (`mech_H2.yaml`: 0.6 to 5.4 K below it, for phi in [0.5, 1.5] and T0 in [1600, 1800] K). Its pair is the steady state itself (zero increments). Repeated so that it weighs in the loss, e.g. 100 per reactor. Inactive: removed by `skip_inactive_points`, as a CFD code skipping inactive states never sends it to the ANN) |
| `zerod_pyro_params` | As `zerod_params`, without `phi_bounds`: the initial mixture is the pure fuel, only `T0_bounds` [K] is sampled. Test conditions in `sim_test_0D_pyro.csv` |
| `oned_prem_params` | `phi_bounds`, `T0_bounds` [K], `n_samples` |
| `oned_diff_params` | `strain_bounds` [1/s], `T0_bounds` [K] (air inlet), `n_samples`, `width` [m], `T_fuel` [K] (fuel inlet, optional, default 300) |
| `augment_dataset` | If `true`, add randomly perturbed states (temperature and $Y_k$, with one random number per species), following Ding *et al.* (`tools/hfrd.py`, shared with the stochastic reactors). The temperature and the mass fraction of N2 change by at most 1/8 of their range in the flamelet states of the same reactor type; the other mass fractions are changed by a power law, $Y_k^{1+d/10}$ with $d$ random in $[-1, 1]$, and normalised (the mechanism must include N2). A perturbed state is kept if its temperature is above 300 K and if its mass fractions of elements (C, H, O, N) are in the range of the flamelet states of the same reactor type (with a 1 % margin). Its heat release rate is recomputed, its progress variable is the one of its flamelet state |
| `augment_relaxation_steps` | Relaxation of the perturbed states with Cantera over this number of `time_step`, as for the [stochastic reactors](#dtb_paramsyaml-stochastic-reactors) (optional, default `0`: none) |
| `scatter_plot_variables` | `[x, y]` columns of the database plotted in `scatter_plot_<x>_<y>.png` (optional, default `[Temperature, H2O]`) |

Cases are sampled in the given bounds with Latin hypercube sampling.

## `dtb_merging.yaml` (merging of databases)

| Key | Description |
|-----|-------------|
| `input_databases` | List of the solution files to merge, relative to the case folder (e.g. `../H2_IGN_KERNEL/STOCH_DTB_H2_POF_2023/solutions.h5`). Their generation yaml (`dtb_params.yaml`, `dtb_params_flmts.yaml` or `dtb_merging.yaml`) must be in the same folder; it is copied to `MERGED_DTB_<suffix>/input_<i>/` |
| `results_folder_suffix` | Results are written in `MERGED_DTB_<suffix>/` |
| `dtb_file` | Name of the merged h5 file (e.g. `solutions.h5`) |
| `pv_species` | Species of the progress variable: an error is raised if they differ from those of an input database |

## `dtb_processing.yaml` (learning database)

| Key | Description |
|-----|-------------|
| `database_params.database_type` | `stoch`, `flamelets` or `merged` (folder `STOCH_DTB_`, `FLAMELETS_DTB_` or `MERGED_DTB_<suffix>`) |
| `database_params.dtb_folder_suffix` | Suffix of the database folder to read |
| `database_params.dtb_file` | h5 file to read (`solutions.h5`, the multi-dt file or the rollout file) |
| `database_params.database_name` | Name of the output subfolder |
| `database_params.dt_var` | `true` for a multi-dt database ($dt$ is an input, always as $\log(dt)$, whatever `log_transform_X`) |
| `database_params.rollout` | `true` for a database from `time_step_type: rollout`, for [rollout training](docs/theory.md#rollout-training) (optional, default `false`; not with `dt_var`; not validated with Box-Cox) |
| `database_params.fuel`, `database_params.mech_file` | Fuel and mechanism |
| `data_processing.log_transform_X`, `log_transform_Y` | 0: none, 1: log, 2: Box-Cox (with `lambda_bct`, optional, default 0.1). `log_transform_Y` > 0 needs `log_transform_X` > 0; with `output_omegas`, both must be the same transform (or `log_transform_Y: 0`) |
| `data_processing.threshold` | Mass fractions are clipped to this value before log transform (to 0 before Box-Cox) |
| `data_processing.floor_margin` | Margin $m$ [-] of the floor of the outputs below `threshold`, with `output_omegas` and `log_transform_Y: 1` (optional, default 0): targets $\ln\max(Y_k(t+dt), \text{threshold}\,e^{-m}) - \ln\max(Y_k(t), \text{threshold})$, so that a species staying below the threshold has target $-m$ instead of 0 and the floor is stable in an autonomous run ([theory](docs/theory.md#floor-margin-of-the-targets-floor_margin)). Inference is unchanged. $\Omega$ (per-point loss weights, undersampling, diagnostics) is computed without the margin; per-species loss weights use the targets with it. Example: `0.1` |
| `data_processing.T_threshold` | States below this temperature [K] are removed |
| `data_processing.output_omegas` | If `true`, outputs are $Y_k(t+dt)-Y_k(t)$ instead of $Y_k(t+dt)$ |
| `data_processing.with_N_chemistry` | If `false`, N2 is removed from inputs and outputs |
| `data_processing.log_excluded_species` | Species kept without log transform (optional) |
| `data_clustering.clustering_method` | `kmeans` or `progvar` (bounds given to `clusterize_dataset`) |
| `data_clustering.clusterize_on` | Multi-dt only: k-means on `phys` (T, $Y_k$), `dt`, or `all` |
| `data_clustering.nb_clusters` | Number of clusters |
| `train_set_size` | Fraction of the states used for training (rest is validation); with `dt_var`, all time steps of a state are in the same set |

## `networks_params.yaml` (training)

| Key | Description |
|-----|-------------|
| `database_path` | Path to the learning database (`STOCH_DTB_<suffix>/<database_name>`) |
| `model_name_suffix` | Model is written in `MODELS/MODEL_<suffix>/` |
| `new_model_folder` | If `true`, (re)create the model folder |
| `networks_types` | One per cluster: `MLP`, `PerSpeciesMLP` (one MLP per species, each predicting the output of its species from the whole input state, all with the definition of the cluster), `DeepONet` or `DeepONetShift` |
| `networks_def` | One per cluster: key of its definition in `clusters` |
| `clusters` | Network definitions (see below) |
| `learning.optimizer` | `adam` (default), `adamw` or `sgd` (Adam and AdamW are fused: one kernel for the update of all the parameters) |
| `learning.weight_decay` | `adamw` only: decoupled weight decay, each step the weights are multiplied by `1 - lr × weight_decay` (Loshchilov & Hutter, ICLR 2019, https://arxiv.org/abs/1711.05101). Default 0.01 (PyTorch default); `0` gives Adam |
| `learning.loss` | `MSE` (default), `L1` or `Huber` |
| `learning.initial_learning_rate` | Default 0.001 |
| `learning.scheduler_option` | `ExpLR` (default), `ReduceLROnPlateau` or `None` |
| `learning.decay_rate` | Decay factor per epoch for `ExpLR` |
| `learning.plateau_factor`, `learning.plateau_patience` | `ReduceLROnPlateau`: the learning rate is multiplied by `plateau_factor` after `plateau_patience` validations without improvement of the validation loss, i.e. `plateau_patience` × `val_every` epochs (optional, defaults 0.5 and 10) |
| `learning.batch_size` | Default 2048 |
| `learning.epochs_list` | Number of epochs, one per cluster |
| `learning.omega_diagnostics_epochs` | With `output_omegas: true`: epochs (from 0) at which the errors and loss share per decade of $\Omega$ are logged (`ERROR_VS_OMEGA`), and the numbers of points, absolute errors and relative errors plotted in `training/cluster_<i>/Omega_points_epoch<e>.png`, `Omega_absolute_error_epoch<e>.png`, `Omega_relative_error_epoch<e>.png`, and the shares of the points and of the loss (training loss of one step: type of loss, element projection and weights as in training; with rollout, first step only) per decade of $\Omega$ (`shares/Omega_loss_share_epoch<e>.png`) and per bin of progress variable (`shares/loss_share_progvar_epoch<e>.png`, 20 bins over the range of the cluster, if `Prog_var_val` is in `training_data.h5`); for the same bins, the gradient of the loss of each bin: shares of the points, loss and gradient norm, and cosine with the total gradient (`shares/gradient_share_Omega_epoch<e>.png`, `gradient_share_progvar_epoch<e>.png`, log lines `GRADIENT_VS_OMEGA`, `GRADIENT_VS_PROGVAR`), and cosines between the gradients of the bins (`shares/gradient_cosines_Omega_epoch<e>.png`, `gradient_cosines_progvar_epoch<e>.png`) (see [theory](docs/theory.md#loss-weighting)). They are always computed for the model kept after training (`_best_epoch<e>`). Default `[]` |
| `learning.seed` | Seed of the random numbers of the training (initial weights, order of the batches), set at the start of each cluster: two trainings with the same seed and inputs give the same networks on CPU (on GPU, possibly up to rounding). Used by the [seed studies](#seed-studies). Default `null`: not seeded, each training is different |
| `learning.val_every` | Validation is computed every `val_every` epochs (default 10) and at the last epoch; the model kept is the one of the best validation |
| `learning.rollout_start_epoch` | With a rollout database: training on the first step only before this epoch, on all the steps after, to save time (one network pass instead of `rollout_steps`). The validation loss stays on all the steps, and the learning rate schedule is not restarted. Default 0 (rollout from the start) |
| `learning.rollout_target` | With a rollout database: `state` (default), loss on the error of the predicted state at each step; `increment`, loss on the predicted increment compared to the true increment of the reference trajectory, as in Liu et al. (2026): the error added at each step, not the accumulated one (see [theory](docs/theory.md#rollout-training)). `increment` needs `output_omegas: true` |
| `learning.precision` | Floating-point type of training: `float64` (default) or `float32` (faster, especially on GPU; check the accuracy against a `float64` training, e.g. the error of the smallest decade of $\Omega$ and the tests). The networks are saved in `float64` in both cases, so testing, inference and NNICE are unchanged |
| `learning.project_elements` | If `true`, the loss is on the state corrected as with `yk_renormalization: 3`; the saved network and inference do not change, but use `yk_renormalization: 3` in simulations (see [theory](docs/theory.md#element-projection-in-training)). Default `false` |
| `learning.raw_state_loss_weight` | With `project_elements`: weight $\lambda$ of the loss on the prediction before projection (default 1) |
| `learning.loss_weighting_p` | **Work in progress** (has not improved the tests so far, see [theory](docs/theory.md#loss-weighting)). Exponent $p$ of the loss weights $(\Omega + \varepsilon)^{-p}$, one per point (or per point and species with `loss_weighting_per_species`), $\Omega^2 = \sum_k (\hat\omega_k/\sigma_k)^2$ with $\hat\omega_k$ the increment of $\ln Y_k$ per step and $\sigma_k$ its standard deviation: points with small increments (burnt gases) count more (see [theory](docs/theory.md#loss-weighting), example: `scripts/H2_IGN_KERNEL_WEIGHTED_LOSS`). Needs `output_omegas: true`, `log_transform_Y: 1` and the MSE loss. With rollout training, all the steps of a rollout have the weight of its first step. The weights flatten the relative error over the decades of $\Omega$, where the usual loss flattens the absolute error: the price of the error of a point goes as (absolute error)$^{2-p}$ (relative error)$^{p}$, so $p = 2$ prices the relative error only and $p = 1$ is halfway. Default 0 (usual loss) |
| `learning.loss_weighting_q` | Exponent $q$ of the density factor $N_{\text{bin}}^{-q}$ of the loss weights, $N_{\text{bin}}$ the number of training points in the bin of $\log_{10}\Omega$ of the point: $q = 1$ is equivalent to `undersample_Omega` without discarding points (see [theory](docs/theory.md#loss-weighting)). Same requirements as `loss_weighting_p`, needs `loss_weighting_eps`. Default 0 |
| `learning.loss_weighting_per_species` | **Work in progress.** If `true`, one weight per point and per species, $(\lvert\hat\omega_k\rvert/\sigma_k + \varepsilon)^{-p}$ times the density factor of the bins of species $k$, normalized to a mean of 1 for each species, instead of one weight per point from $\Omega$: prices the relative error of each species on its own increment. Increments of intermediates cross 0 in the reaction zone and get large weights: take $\varepsilon$ larger than with $\Omega$ (see [theory](docs/theory.md#loss-weighting)). Needs `loss_weighting_p` or `loss_weighting_q > 0`. Default `false` |
| `learning.loss_weighting_normalization` | **Work in progress.** With `loss_weighting_per_species`: `species` normalizes the weights to a mean of 1 for each species (each species keeps its share of the usual loss), `global` to a mean of 1 over all species (with $p = 2$ the loss then accepts the same error $\varepsilon\sigma_k + \lvert\hat\omega_k\rvert$ for every species, the mixed tolerance of an ODE solver; species with mostly small increments get a larger share, much larger with a small $\varepsilon$), see [theory](docs/theory.md#loss-weighting). Default `species` |
| `learning.loss_weighting_min_count` | With `loss_weighting_q > 0`: floor of $N_{\text{bin}}$, which bounds the weights of rare bins (default 100) |
| `learning.loss_weighting_eps` | With `loss_weighting_p > 0` or `loss_weighting_q > 0`: floor $\varepsilon$ [-] of $\Omega$, in units of $\sigma_k$, which bounds the weights. Of the order of the error the network can reach: see the median error per decade of $\Omega$ in the training log (`ERROR_VS_OMEGA`, logged for every training with `output_omegas: true`) |
| `learning.uncertainty_weighting` | **Work in progress, for tests only**: not validated, no significant gain so far, do not use for production models (see [theory](docs/theory.md#uncertainty-weighting), example: `scripts/H2_IGN_KERNEL_UNCERTAINTY`). If `true`, learnable weights of the species ([Kendall et al. 2018](https://arxiv.org/abs/1705.07115)): the loss is $\frac{1}{N n}\sum_{i,k} e^{-s_k} r_{ik}^2 + \frac{1}{n}\sum_k s_k$, $r_{ik}$ the scaled residual of output $k$ and $s_k$ learned with the network (start at 0). At the optimum $e^{s_k}$ is the MSE of output $k$: each output gets a weight inversely proportional to its own error, whatever its standard deviation. The validation loss (best model) uses the current weights; the weights are logged (`UNCERTAINTY_WEIGHTS`, normalized to a mean of 1). Needs the MSE loss, not with `loss_weighting_p` or `loss_weighting_q`. Default `false` |

An MLP definition contains:

+ `nb_units_in_layers_list`: neurons in each hidden layer
+ `layers_activation_list`: activation of each layer, including output (`relu`, `gelu`, `gelu_tanh` (tanh approximation of GELU, $0.5\,x\,(1 + \tanh(\sqrt{2/\pi}\,(x + 0.044715\,x^3)))$, written `GELUTanh` in the h5 export: in NNICE as fast as `swish`, 4 to 6 times faster than the exact `gelu`), `tanh`, `swish` ($x\,\sigma(x)$, PyTorch `SiLU`, written `SiLU` in the h5 export), `smelu` (smooth ReLU with $\beta = 1$: $0$ for $x \le -1$, $(x+1)^2/4$ for $|x| < 1$, $x$ for $x \ge 1$, [Shamir & Lin 2022](https://arxiv.org/abs/2202.06499)), `squareplus` ($(x + \sqrt{x^2 + 4})/2$, [Barron 2021](https://arxiv.org/abs/2112.11687)), `softsign` ($x / (1 + |x|)$); these three have no exponential and cost in NNICE between `relu` and `tanh`, `id`; case-insensitive)
+ `layers_type`: type of each layer, including output (`dense` or `resnet`)

For `PerSpeciesMLP`, this definition is that of the network of each species (one output), with dense layers only. The networks of all species are computed together (weights of a layer stacked for all species, one batched product per layer), as in the inference of NNICE, which is much faster than one network after the other. Example: `scripts/H2_IGN_KERNEL_PER_SPECIES`.

For `DeepONet`, these three keys are dicts with `branch` and `trunk` entries (plus `shift` for `DeepONetShift`), and `n_neurons` is added. The branch (and the shift) take the state $[T, f(Y)]$, the trunk takes $\log(dt)$ (plus the shift): DeepONets need a database with multiple $dt$ (`dt_var: true`). Output $k$ is $\sum_j b_{k n + j} t_{k n + j}$, $j < n$ = `n_neurons`. Their h5 export (`cluster<i>_model.h5`, `nnice_model.h5`) has one group per network (`branch`, `trunk`, `shift`) and the attribute `n_neurons`.

## `nn_testing.yaml` (testing)

| Key | Description |
|-----|-------------|
| `models_folder` | Model folder in `MODELS/` (e.g. `MODEL_H2_POF_2023`) |
| `spec_to_plot` | Species plotted, and on which 1-D errors are computed. Write `"NO"` with quotes: YAML reads an unquoted `NO` as the boolean `false` (same for any list of species in the YAML inputs) |
| `drift_species` | Optional, default `[]`: species whose drift after equilibrium is computed and plotted in the 0-D cases, against CVODE continued over the stability steps (`Y_drift_<species>_percent`, `Y<species>_stability.png`, needs `stability_factor` > 0) |
| `yk_renormalization` | Correction of the ANN mass fractions to conserve the elements: `0` none, `1` one species per element, `2` Wan *et al.* (2020), `3` Wan *et al.* extended to O (see [theory](docs/theory.md#element-conservation-of-the-ann-mass-fractions-yk_renormalization)). Negative predicted mass fractions are clipped to 0 before the correction, also in training (Warning: it must be consistent with CFD use) |
| `hybrid_ann_cvode` | Hybrid ANN/CVODE model of Mehl & Aubagnac-Karkar (2023): CVODE is used instead of the ANN when the conservation error of its prediction exceeds `hybrid_ann_cvode_tol`. `0`: never. `1`: error on the sum of mass fractions $\|\sum_k Y_k - 1\|$. `2`: largest relative error on the element mass fractions (see [theory](docs/theory.md#hybrid-anncvode-model-hybrid_ann_cvode)) |
| `hybrid_ann_cvode_tol` | Tolerance on the conservation error [-] (in the paper, about `2.0e-04` for `1` and `2.0e-03` for `2`) |
| `device` | Optional, device of the networks: `cpu` (as in a first CFD use) or `cuda`; absent or `null`: `cuda` if available, else `cpu` |
| `skip_inactive` | Optional, default `false`: inactive states (chemistry negligible over `dt`, criterion `log` of OneDCombustion, see [theory](docs/theory.md#inactive-states-skip_inactive)) are kept unchanged by the ANN, as in a CFD code: steps of the 0D cases (cluster -1, counted in `skipped_calls`) including the stability steps, points of the 1D cases. The CVODE reference is not skipped |
| `torch_threads` | Optional, number of CPU threads of torch: 1 as one MPI rank per core in a CFD code (small batches are also faster); absent or `null`: torch default (one per core), 1 with several MPI ranks |
| `0D_ignition` | Series of 0-D ignitions of fuel/air: `phi`, `T0` [K], `pressure` [Pa], `dt` [s], `T_eq_tolerance` [K] (CVODE and ANN stop when the CVODE temperature is this close to equilibrium and changes by less than this over a step), `max_simulation_time` [s] (end time if equilibrium is not reached), `stability_factor` [-] (ANN continued after equilibrium for this times the number of steps, 0 to skip), `cvode_initial_steps` (optional, default 0: number of first steps done by CVODE instead of the ANN, 1 for a database generated with `skip_initial_state`), `dT_tolerance` [K] (optional, default `T_eq_tolerance`: tolerance on the change of the CVODE temperature over a step in the equilibrium criterion, as `dT_tolerance` of the 0D reactors database) |
| `0D_pyrolysis` | Series of 0-D pyrolysis: `T0` [K], `pressure` [Pa], `dt` [s], `T_eq_tolerance` [K], `max_simulation_time` [s], `stability_factor` [-], `cvode_initial_steps`, `dT_tolerance` [K], `diluent` (species or `null`), `X_diluent` [-] |
| `1D_premixed` | Series of 1-D premixed flames: `phi`, `T0` [K], `pressure` [Pa], `dt` [s], `T_threshold` [K] (ANN not applied below), `x_window` |
| `1D_diffusion` | Series of 1-D counterflow flames of pure fuel against air: `strain` [1/s], `T_ox` [K], `T_fuel` [K], `pressure` [Pa], `dt` [s], `width` [m], `T_threshold` [K], `x_window` |
| `validation_set` | `run`, `max_points_scatter` (maximum number of points plotted per cluster). Also checks a priori the criteria of the hybrid ANN/CVODE model on the validation states: $e_\Sigma$ and $e_e$ of one ANN step against its mean normalized error (see [theory](docs/theory.md#hybrid-anncvode-model-hybrid_ann_cvode)) |
| `speedup_benchmark` | `run`, `batch_sizes` (numbers of states per network call), `dt` [s] (training time step for constant time step models), `pressure` [Pa], `nb_states_cvode` |

Each series section has `run` (run the series or not) and `plots` (plots of each case). Parameters given as lists are swept (all combinations are run), others are the same for all cases. `x_window` is `[x_min, x_max]` [m] for the 1-D errors and plots, or `null` for the whole flame. The 1-D diffusion flame has the setup of the flamelets database (mixture-averaged transport). `conditions_file` (0-D ignition and pyrolysis, 1-D premixed and diffusion) runs the test simulations set aside by a flamelets database (`FLAMELETS_DTB_<suffix>/sim_test_0D.csv`, `sim_test_0D_pyro.csv`, `sim_test_1D_prem.csv`, `sim_test_1D_diff.csv`): each row gives one simulation (`Phi`, `T0` → `phi`, `T0`; for pyrolysis `T0` → `T0`; for diffusion flames `Strain`, `T0` → `strain`, `T_ox`), run with every combination of the other parameters of the section (e.g. each `dt`); `null` to use the parameters of the section.

# Tests

```
pytest tests/
```

Tests 01 to 04 check a small H2 stochastic reactors database, its resampling, its multi-dt version and its processing against reference histograms; the database is built once per session in a temporary folder by the fixtures of `conftest.py` (`h2_stoch_database.py`). All tests are independent: they can run in any order, alone, or in several sessions at the same time. Tests 05 to 32 run on small cases in temporary folders (test 19 runs `mpiexec -n 2` and is skipped without `mpiexec`) (`h2_learning_database.py` builds a small H2 learning database for tests 08, 09, 13, 22 and 23). Each test file starts with a description of what it tests.
