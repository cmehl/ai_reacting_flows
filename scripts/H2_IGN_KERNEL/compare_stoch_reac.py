# Comparison of stochastic reactors databases with a reference (inputs in compare_stoch_reac.yaml): here CVODE chemistry
# (dtb_params.yaml) and ANN chemistry (dtb_params_ann.yaml)
# python compare_stoch_reac.py

import os
import shutil

import oyaml as yaml

from ai_reacting_flows.stochastic_reactors_data_gen.compare_databases import compare_stoch_databases

with open("compare_stoch_reac.yaml", "r") as file:
    params = yaml.safe_load(file)

errors = compare_stoch_databases(**params)
print(yaml.dump(errors, default_flow_style=False, sort_keys=False))

# Copy of the inputs to document the comparison
shutil.copy("compare_stoch_reac.yaml", os.path.join(params["save_folder"], "compare_stoch_reac.yaml"))
