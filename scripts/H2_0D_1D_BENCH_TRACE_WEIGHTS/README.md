# H2/air benchmark (0D ignition and 1D premixed flames), traces switched off in the loss (tested)

Same case as `H2_0D_1D_BENCH` (database, processing, networks and testing inputs identical), trained with the
solver-like weights without $\sigma_k^2$ (`loss_weighting_Y_star: 1.0e-06`, `loss_weighting_trace_only: true` in
`networks_params.yaml`, see [theory](../../docs/theory.md#solver-like-loss)): weights $(Y_k / (Y_k + Y^*))^2$, the
usual loss for the species present and the traces ($Y_k \ll Y^* = 10^{-6}$) switched off. The model is written in
`MODELS/MODEL_H2_0D_1D_BENCH_TRACE_WEIGHTS/`, to compare with `MODEL_H2_0D_1D_BENCH` and
`MODEL_H2_0D_1D_BENCH_SOLVER_WEIGHTS`.

**Result:** not better than the usual loss: 0D median simulation errors 0.0051 and 0.0099 against 0.0037 and 0.0030 for `H2_0D_1D_BENCH` (2 trainings each, 2x80 networks), 1D flames unchanged (see [theory](../../docs/theory.md#solver-like-loss)).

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
