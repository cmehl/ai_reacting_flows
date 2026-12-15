# Usage

After installing the package (see the main `README.md`), you can run the following commands to generate and process the database. Replace `X` with the number of cores you want to use for parallel execution:

```bash
mpirun -n X python generate_stoch_dtb.py
python dtb_processing.py
python ann_model_learning.py
```

The database of `dtb_params.yaml` is augmented with HFRD perturbed states (`augment_dataset: true`, see the main `README.md`).

To test the resulting neural network on a 0D case, use:
```bash
python ann_model_testing.py
```
To run the stochastic reactors with the ANN chemistry of `MODELS/MODEL_H2_POF_2023` instead of CVODE (results in
`STOCH_DTB_H2_POF_2023_ANN/`, the training database is kept), use:
```bash
mpirun -n X python generate_stoch_dtb.py dtb_params_ann.yaml
```

To compare the CVODE and ANN stochastic reactors, or more databases (particle-wise errors, mean curves, conditional means on the
progress variable, element conservation; inputs in `compare_stoch_reac.yaml`, results in `compare_stoch_reac/`), use:
```bash
python compare_stoch_reac.py
```
