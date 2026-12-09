"""
Export of a trained model for NNICE (C++ inference of the networks in CFD codes): one self-describing
HDF5 file, MODELS/MODEL_<suffix>/nnice_model.h5, with everything needed to reproduce the ARF chemistry
step (NNInference.network_step), and reference values of this step on a few states to check the
implementation in the CFD code.

The model is loaded with NNInference: the file describes the model exactly as ARF uses it.
Written at the end of training (NN_manager.train_all_clusters). For an existing model folder:

    python -m ai_reacting_flows.ann_model_generation.nnice_export MODELS/MODEL_<suffix> [run_folder]

run_folder: folder of networks_params.yaml at training (default: two levels above the model folder).

Layout (format_version 1), arrays with one row per point / cluster:

/                     attrs: format_version, arf_commit, model_name
/metadata             attrs (lists of names as string arrays):
                        species_mechanism   all species of the mechanism, in order
                        species_ANN         network species (N2 removed without N chemistry), in order
                        input_names         network inputs: Temperature, species_ANN, (dt if dt_var)
                        output_names        network outputs: species_ANN
                        log_transform_X/Y   0: none, 1: log(max(Y, threshold)), 2: Box-Cox (max(Y, 0)**lambda_bct - 1) / lambda_bct
                                            (inverse: max(lambda_bct y + 1, 0)**(1 / lambda_bct))
                        threshold [-], lambda_bct [-], log_excluded_species (kept on a linear scale)
                        output_omegas       outputs are increments (see tools/transforms.py, output_to_Yk)
                        dt_var, dt_eps [s]  if dt_var: last input log(max(dt, dt_eps)), dt [s]
                        with_N_chemistry, nb_clusters, network_types (one per cluster: MLP, PerSpeciesMLP,
                        DeepONet, DeepONetShift)
                        clustering_method   none, kmeans or progvar
                        clusterize_on       k-means features: phys [T, transformed Y], dt [log dt], all [T, transformed Y, log dt]
                        pv_species          species of the progress variable (progvar clustering)
/cluster_<i>/network  network, same layout as cluster<i>_model.h5 (attr network_type):
                        MLP: dense_layer_<j>, hidden_residual_block_<j> (shortcut if the width changes), output_layer
                        PerSpeciesMLP: species_<k>, one MLP per output
                        DeepONet(Shift) (dt_var only): branch, trunk (shift) MLPs, attr n_neurons. With the scaled
                          input [state, log dt]: b = branch(state), t = trunk(log dt) (DeepONetShift:
                          trunk(log dt + shift(state))), output k = sum_j b[k n_neurons + j] t[k n_neurons + j]
/cluster_<i>/scaler_X mean, std of the network inputs: x_scaled = (x - mean) / std
/cluster_<i>/scaler_Y mean, std of the network outputs: y = mean + std * y_scaled
/clustering           kmeans: centroids (n_clusters, n_features) in scaled features, feature_names,
                              scaler/mean, scaler/std: features_scaled = (features - mean) / std,
                              cluster = index of the nearest centroid (Euclidean distance)
                      progvar: bounds (nb_clusters + 1): cluster i if bounds[i] <= c < bounds[i+1], with
                              c = (Yc - Yc_u) / (Yc_eq - Yc_u) clipped to [0, 1] (Yc: sum of pv_species,
                              u: unburnt, eq: HP equilibrium), c = 1 in the last cluster
/check                reference values of NNInference on states taken in the validation data (some mass
                      fractions set to 0 or -1e-12, to check the clipping):
                        T [K], Y [-] (all species), dt [s], cluster, network_input_unscaled, network_input,
                        network_output, network_output_unscaled, Y_ANN_new [-] (network species at t+dt,
                        before element correction); kmeans: kmeans_features, kmeans_features_scaled;
                        progvar: progvar [-] and progvar_cluster (cluster of these progress variables)

Standard deviations are stored after the rule of sklearn StandardScaler (std = 1 if the variance is 0).
"""

import os
import sys
import subprocess

import h5py
import numpy as np
import oyaml as yaml

import ai_reacting_flows.tools.transforms as transforms
from ai_reacting_flows.ann_model_generation.NN_inference import NNInference
from ai_reacting_flows.databases_processing.processing_parameters import write_processing_parameters

FORMAT_VERSION = 1
FILE_NAME = "nnice_model.h5"

# Number of reference states per cluster in /check
N_CHECK_PER_CLUSTER = 5


def export_nnice_model(models_folder, run_folder):
    """Writes models_folder/nnice_model.h5 for the model in models_folder (trained in run_folder)."""

    nn = NNInference(models_folder, run_folder, device="cpu")
    path = os.path.join(models_folder, FILE_NAME)

    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["arf_commit"] = _arf_commit()
        f.attrs["model_name"] = os.path.basename(os.path.normpath(models_folder))

        _write_metadata(f.create_group("metadata"), nn)

        for i_cluster in range(nn.nb_clusters):
            _write_cluster(f.create_group(f"cluster_{i_cluster}"), nn, i_cluster)

        if nn.clustering_method is not None:
            _write_clustering(f.create_group("clustering"), nn)

        _write_check(f.create_group("check"), nn)

    print(f">> NNICE model written in {path}")


def _arf_commit():
    """Git commit of the ARF sources, 'unknown' outside a git repository."""

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _clusterize_on(nn):
    """Features of k-means clustering: on the time step only with multiple dt (as in NNInference)."""

    return nn.clusterize_on if nn.dt_var else "phys"


def _network_types(nn):
    """Network type of each cluster, as given in networks_params.yaml (MLP, PerSpeciesMLP, DeepONet, DeepONetShift)."""

    with open(os.path.join(nn.models_folder, "networks_params.yaml"), "r") as file:
        return list(yaml.safe_load(file)["networks_types"])


def _write_metadata(grp, nn):

    input_names = ["Temperature"] + nn.spec_list_ANN
    if nn.dt_var:
        input_names = input_names + ["dt"]

    write_processing_parameters(grp, {
        "species_mechanism": list(nn.spec_list_ref),
        "species_ANN": list(nn.spec_list_ANN),
        "input_names": input_names,
        "output_names": list(nn.spec_list_ANN),
        "log_transform_X": nn.log_transform_X,
        "log_transform_Y": nn.log_transform_Y,
        "threshold": nn.threshold,
        "lambda_bct": nn.lambda_bct,
        "log_excluded_species": list(nn.log_excluded_species),
        "output_omegas": nn.output_omegas,
        "dt_var": nn.dt_var,
        "dt_eps": transforms.DT_EPS,
        "with_N_chemistry": not nn.remove_N2,
        "nb_clusters": nn.nb_clusters,
        "network_types": _network_types(nn),
        "clustering_method": nn.clustering_method if nn.clustering_method is not None else "none",
        "clusterize_on": _clusterize_on(nn),
        "pv_species": list(nn.pv_species),
    })


def _write_cluster(grp, nn, i_cluster):

    # Network: copy of the h5 export of NN_manager (layout read by NNICE)
    with h5py.File(os.path.join(nn.models_folder, f"cluster{i_cluster}_model.h5"), "r") as src:
        network = grp.create_group("network")
        for name in src:
            src.copy(src[name], network, name=name)
        for key, value in src.attrs.items():   # DeepONet: n_neurons
            network.attrs[key] = value
    network.attrs["network_type"] = _network_types(nn)[i_cluster]

    # Scalers (mean, std), as used by NNInference
    for name, scaler in [("scaler_X", nn.Xscaler_list[i_cluster]), ("scaler_Y", nn.Yscaler_list[i_cluster])]:
        sub = grp.create_group(name)
        sub.create_dataset("mean", data=scaler[:, 0])
        sub.create_dataset("std", data=scaler[:, 1])


def _write_clustering(grp, nn):

    grp.attrs["method"] = nn.clustering_method

    # k-means: centroids in scaled features, scaler of the features (sklearn StandardScaler: scale_ is the std, 1 if the variance is 0)
    if nn.clustering_method == "kmeans":
        clusterize_on = _clusterize_on(nn)

        if clusterize_on == "dt":
            feature_names = ["dt"]
        elif clusterize_on == "all":
            feature_names = ["Temperature"] + nn.spec_list_ANN + ["dt"]
        else:
            feature_names = ["Temperature"] + nn.spec_list_ANN

        grp.attrs["feature_names"] = np.array(feature_names, dtype=h5py.string_dtype())
        grp.create_dataset("centroids", data=nn.kmeans.cluster_centers_)
        grp.create_dataset("scaler/mean", data=nn.kmeans_scaler.mean_)
        grp.create_dataset("scaler/std", data=nn.kmeans_scaler.scale_)

    # Progress variable: bounds of the clusters
    elif nn.clustering_method == "progvar":
        grp.create_dataset("bounds", data=np.asarray(nn.c_bounds, dtype=float))


def _check_states(nn):
    """States T [K] (n), Y [-] (n, n_species), dt [s] (n) taken in the validation data of each cluster
    (N_CHECK_PER_CLUSTER evenly spaced points), from the network inputs (inverse scaling and transform),
    and the cluster of the validation data they come from (n). Without N chemistry, Y_N2 = 1 - sum of
    the other species. The validation data are already clipped: to check the clipping before the transforms,
    the smallest network species of every third state is set to 0, and of the next one to -1e-12."""

    T, Y_ANN, dt, origin = [], [], [], []

    with h5py.File(os.path.join(nn.dataset_path, "training_data.h5"), "r") as f:
        for i_cluster in range(nn.nb_clusters):
            X_val = f[f"CLUSTER_{i_cluster}"]["X_val"][()]
            idx = np.linspace(0, len(X_val) - 1, min(N_CHECK_PER_CLUSTER, len(X_val))).astype(int)

            x = transforms.unscale(X_val[idx], nn.Xscaler_list[i_cluster][:, 0], nn.Xscaler_list[i_cluster][:, 1])
            n_sp = nn.nb_species_ANN

            T.append(x[:, 0])
            Y_ANN.append(transforms.inverse_species(x[:, 1:1 + n_sp], nn.spec_list_ANN, nn.log_transform_X,
                                                    nn.lambda_bct, nn.log_excluded_species))

            # Time step: last input with multiple dt, not used otherwise
            dt.append(np.exp(x[:, -1]) if nn.dt_var else np.zeros(len(idx)))
            origin.append(np.full(len(idx), i_cluster))

    T, Y_ANN, dt, origin = np.concatenate(T), np.vstack(Y_ANN), np.concatenate(dt), np.concatenate(origin)

    # Mass fractions below the clipping values (threshold for log, 0 for Box-Cox)
    for p in range(len(T)):
        k = np.argmin(Y_ANN[p])
        if p % 3 == 0:
            Y_ANN[p, k] = 0.0
        elif p % 3 == 1:
            Y_ANN[p, k] = -1.0e-12

    # All species of the mechanism
    Y = np.zeros((len(T), len(nn.spec_list_ref)))
    Y[:, [nn.spec_list_ref.index(spec) for spec in nn.spec_list_ANN]] = Y_ANN
    if nn.remove_N2:
        Y[:, nn.spec_list_ref.index("N2")] = np.maximum(1.0 - Y_ANN.sum(axis=1), 0.0)

    return T, Y, dt, origin


def _write_check(grp, nn):

    T, Y, dt, origin = _check_states(nn)

    # Progress variable clustering: the progress variable needs the unburnt state, not known here; the network
    # step uses the cluster of each validation point, and the bounds are checked on given progress variables
    if nn.clustering_method == "progvar":
        clusters = origin
        progvar = np.linspace(-0.05, 1.05, 23)
        grp.create_dataset("progvar", data=progvar)
        grp.create_dataset("progvar_cluster", data=nn.attribute_clusters(np.zeros(len(progvar)), None, 0.0, progvar))

    # k-means (or one cluster): clusters of NNInference
    else:
        clusters = nn.attribute_clusters(T, Y, dt, None)

    # k-means features, before and after scaling
    if nn.clustering_method == "kmeans":
        Y_ANN = Y[:, [nn.spec_list_ref.index(spec) for spec in nn.spec_list_ANN]]
        features = transforms.kmeans_features(T, Y_ANN, dt, nn.spec_list_ANN, _clusterize_on(nn), nn.log_transform_X,
                                              nn.threshold, nn.lambda_bct, nn.log_excluded_species)
        grp.create_dataset("kmeans_features", data=features)
        grp.create_dataset("kmeans_features_scaled", data=nn.kmeans_scaler.transform(features))

    step = nn.network_step(T, Y, dt, clusters)

    grp.create_dataset("T", data=T)
    grp.create_dataset("Y", data=Y)
    grp.create_dataset("dt", data=dt)
    grp.create_dataset("cluster", data=np.asarray(clusters, dtype=int))
    for name, values in step.items():
        grp.create_dataset(name, data=values)


if __name__ == "__main__":
    models_folder = sys.argv[1]
    run_folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(models_folder, "..", "..")
    export_nnice_model(models_folder, run_folder)
