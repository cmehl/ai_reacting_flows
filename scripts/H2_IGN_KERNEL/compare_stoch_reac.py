# Comparison of the mean evolution of temperature and species of two stochastic reactors databases:
# here CVODE chemistry (dtb_params.yaml) and ANN chemistry (dtb_params_ann.yaml)
# python compare_stoch_reac.py

from ai_reacting_flows.stochastic_reactors_data_gen.post_processing import compare_mean_evolution

stoch_dtb_folders = ["./STOCH_DTB_H2_CURL", "./STOCH_DTB_H2_POF_2023_ANN"]
labels = ["CVODE", "ANN"]
variables = ["Temperature", "H2", "O2", "H2O", "H", "O", "OH", "HO2", "H2O2"]
save_folder = "./compare_stoch_reac"

compare_mean_evolution(stoch_dtb_folders, labels, variables, save_folder)
