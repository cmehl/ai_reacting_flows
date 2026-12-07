# H2/air benchmark (0D ignition and 1D premixed flames), solver-like loss (tested)

Same case as `H2_0D_1D_BENCH` (database, processing, networks and testing inputs identical), trained with the
solver-like weights of the loss (`loss_weighting_Y_star: 1.0e-06` in `networks_params.yaml`, see
[theory](../../docs/theory.md#solver-like-loss)): the error of each species is measured as CVODE does,
$\delta Y_k / (Y_k + Y^*)$, relative above $Y^* = 10^{-6}$ (Cantera atol / rtol) and absolute below, with the same
tolerance for all species. The model is written in `MODELS/MODEL_H2_0D_1D_BENCH_SOLVER_WEIGHTS/`, to compare
with `MODEL_H2_0D_1D_BENCH`.

**Result:** not better than the usual loss: 0D median simulation errors 0.016 and 0.0052 against 0.0037 and 0.0030 for `H2_0D_1D_BENCH` (2 trainings each, 2x80 networks), 3 failed lean cases in one training (see [theory](../../docs/theory.md#solver-like-loss)).

# Usage

After installing the package (see the main `README.md`), replace `X` with the number of cores:

```bash
mpirun -n X python generate_0D_dtb.py
python dtb_processing.py
python ann_model_learning.py
mpirun -n X python ann_model_testing.py
```

The database can also be copied (or linked) from `H2_0D_1D_BENCH/FLAMELETS_DTB_H2_0D_1D_BENCH`, generated and
processed with the same inputs. On orion, the training can be submitted with `sbatch ann_training_gpu.sh` (one GPU),
`ann_training_cpu.sh` or `ann_training_multi_gpu.sh` (several trainings at once, e.g. a seed study).
