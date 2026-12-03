"""
Test 46: export of the model for NNICE (nnice_model.h5, ann_model_generation/nnice_export.py).

Trains the small H2 model (N2 removed, log transform, outputs as increments of ln Y) with one cluster,
two k-means clusters and two progress variable clusters (tanh), and with one cluster and swish (SiLU) the
tanh approximation of GELU (GELUTanh), SmeLU, squareplus or softsign; the export is written at the end of training.
Check:
- metadata: species, inputs, transforms and clustering of the learning database;
- networks: copies of cluster<i>_model.h5; scalers: std = sqrt(variance) of the learning database;
- the reference values of /check are recomputed with numpy from the file only (as a CFD code would):
  transform, scaling, network (weights and activations of the file), inverse scaling, Y(t+dt), and the
  clusters (nearest centroid of the scaled k-means features, or progress variable bounds).
With a multi-dt database (dt_var), MLP, DeepONet and DeepONetShift: log(dt) last input, and the reference
values recomputed from the file (DeepONet: branch, trunk and shift networks, n_neurons).

Independent of the other tests.
"""
import os
import pickle
import joblib
import h5py
import numpy as np
import oyaml as yaml
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from ai_reacting_flows.ann_model_generation.NN_manager import NN_manager
import cantera as ct
from h2_learning_database import write_h2_learning_database, threshold, mech_file

DTB = "STOCH_DTB_TEST/dtb"


def make_two_clusters(method, T_in, Y_in):
    """Two clusters (same data in both), with the clustering files of LearningDatabase.clusterize_dataset."""

    with h5py.File(f"{DTB}/training_data.h5", "a") as f:
        f.copy(f["CLUSTER_0"], "CLUSTER_1")

    with open(f"{DTB}/dtb_processing.yaml") as file:
        dtb_processing = yaml.safe_load(file)
    dtb_processing["data_clustering"].update({"clustering_method": method, "nb_clusters": 2})
    with open(f"{DTB}/dtb_processing.yaml", "w") as file:
        yaml.dump(dtb_processing, file, default_flow_style=False)

    with open("networks_params.yaml") as file:
        params = yaml.safe_load(file)
    params["networks_types"] = ["MLP", "MLP"]
    params["networks_def"] = ["cluster0", "cluster0"]
    params["learning"]["epochs_list"] = [1, 1]
    with open("networks_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    # k-means on [T, log Y] (N2 removed), scaled
    if method == "kmeans":
        features = np.column_stack([T_in, np.log(np.maximum(np.delete(Y_in, ct.Solution(mech_file).species_index("N2"), axis=1), threshold))])
        scaler = StandardScaler().fit(features)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit(scaler.transform(features))

        with open(f"{DTB}/kmeans_model.pkl", "wb") as f:
            pickle.dump(kmeans, f)
        joblib.dump(scaler, f"{DTB}/Xscaler_kmeans.pkl")
        np.savetxt(f"{DTB}/kmeans_norm.dat", np.vstack([scaler.mean_, scaler.var_]).T)
        np.savetxt(f"{DTB}/km_centroids.dat", kmeans.cluster_centers_.T)

    # Progress variable bounds
    else:
        with open(f"{DTB}/c_bounds.pkl", "wb") as f:
            pickle.dump([0.0, 0.5, 1.0], f)


def network_forward(grp, x):
    """Forward pass of a dense network of the h5 export (dense_layer_<i>, output_layer) with numpy."""

    act = {"tanh": np.tanh, "relu": lambda v: np.maximum(v, 0.0), "silu": lambda v: v / (1.0 + np.exp(-v)),
           "gelutanh": lambda v: 0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v**3))),
           "smelu": lambda v: np.where(v <= -1.0, 0.0, np.where(v >= 1.0, v, 0.25 * (v + 1.0)**2)),
           "squareplus": lambda v: 0.5 * (v + np.sqrt(v * v + 4.0)), "softsign": lambda v: v / (1.0 + np.abs(v)),
           "identity": lambda v: v}
    names = sorted([k for k in grp if k.startswith("dense_layer_")], key=lambda k: int(k.split("_")[-1])) + ["output_layer"]

    for name in names:
        x = act[grp[name].attrs["activation"].lower()](x @ grp[name]["kernel:0"][()] + grp[name]["bias:0"][()])

    return x


@pytest.mark.parametrize("clustering, activation", [("none", "tanh"), ("kmeans", "tanh"), ("progvar", "tanh"), ("none", "swish"),
                                                        ("none", "gelu_tanh"), ("none", "smelu"), ("none", "squareplus"),
                                                        ("none", "softsign")])
def test_nnice_export(tmp_path, clustering, activation):
    os.chdir(tmp_path)
    T_in, Y_in, _ = write_h2_learning_database(tmp_path)

    nb_clusters = 1
    if clustering != "none":
        make_two_clusters(clustering, T_in, Y_in)
        nb_clusters = 2

    # Activation of the hidden layer
    with open("networks_params.yaml") as file:
        params = yaml.safe_load(file)
    params["clusters"]["cluster0"]["layers_activation_list"] = [activation, "Id"]
    with open("networks_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    NN_manager().train_all_clusters()

    with h5py.File("MODELS/MODEL_TEST/nnice_model.h5", "r") as f:

        # Metadata
        meta = f["metadata"].attrs
        species_ANN = [s for s in meta["species_mechanism"] if s != "N2"]
        assert f.attrs["format_version"] == 1
        assert list(meta["species_ANN"]) == species_ANN and list(meta["output_names"]) == species_ANN
        assert list(meta["input_names"]) == ["Temperature"] + species_ANN
        assert meta["log_transform_X"] == 1 and meta["log_transform_Y"] == 1 and meta["threshold"] == threshold
        assert meta["output_omegas"] and not meta["dt_var"] and not meta["with_N_chemistry"]
        assert meta["nb_clusters"] == nb_clusters and meta["clustering_method"] == clustering
        assert list(meta["network_types"]) == ["MLP"] * nb_clusters
        assert f["cluster_0/network/dense_layer_1"].attrs["activation"] == {"tanh": "Tanh", "swish": "SiLU", "gelu_tanh": "GELUTanh", "smelu": "SmeLU",
                                                                         "squareplus": "Squareplus", "softsign": "Softsign"}[activation]

        # Networks and scalers
        with h5py.File(f"{DTB}/training_data.h5", "r") as dtb:
            for i in range(nb_clusters):
                grp = f[f"cluster_{i}"]
                with h5py.File(f"MODELS/MODEL_TEST/cluster{i}_model.h5", "r") as src:
                    for layer in src:
                        assert np.array_equal(grp["network"][layer]["kernel:0"][()], src[layer]["kernel:0"][()])
                        assert grp["network"][layer].attrs["activation"] == src[layer].attrs["activation"]
                assert np.allclose(grp["scaler_X/std"][()], np.sqrt(dtb[f"CLUSTER_{i}"]["Xscaler"][:, 1]), rtol=1.0e-14)
                assert np.allclose(grp["scaler_Y/mean"][()], dtb[f"CLUSTER_{i}"]["Yscaler"][:, 0], rtol=1.0e-14)

        # Reference values recomputed from the file only
        check = f["check"]
        T, Y, clusters = check["T"][()], check["Y"][()], check["cluster"][()]
        cols = [list(meta["species_mechanism"]).index(s) for s in species_ANN]
        assert len(T) == 5 * nb_clusters

        x_unscaled = np.column_stack([T, np.log(np.maximum(Y[:, cols], threshold))])
        assert np.allclose(x_unscaled, check["network_input_unscaled"][()], rtol=1.0e-13)

        for i in range(nb_clusters):
            idx = clusters == i
            grp = f[f"cluster_{i}"]
            x = (x_unscaled[idx] - grp["scaler_X/mean"][()]) / grp["scaler_X/std"][()]
            y = network_forward(grp["network"], x)
            y_t = grp["scaler_Y/mean"][()] + grp["scaler_Y/std"][()] * y

            assert np.allclose(x, check["network_input"][idx], rtol=1.0e-12, atol=1.0e-12)
            assert np.allclose(y, check["network_output"][idx], rtol=1.0e-12, atol=1.0e-12)
            assert np.allclose(y_t, check["network_output_unscaled"][idx], rtol=1.0e-12, atol=1.0e-12)
            assert np.allclose(np.exp(x_unscaled[idx, 1:] + y_t), check["Y_ANN_new"][idx], rtol=1.0e-12, atol=1.0e-20)

        # Clustering
        if clustering == "kmeans":
            scaled = (x_unscaled - f["clustering/scaler/mean"][()]) / f["clustering/scaler/std"][()]
            assert np.allclose(scaled, check["kmeans_features_scaled"][()], rtol=1.0e-12, atol=1.0e-12)
            distances = ((scaled[:, None, :] - f["clustering/centroids"][()][None, :, :])**2).sum(axis=2)
            assert np.array_equal(distances.argmin(axis=1), clusters)
            assert list(f["clustering"].attrs["feature_names"]) == ["Temperature"] + species_ANN

        elif clustering == "progvar":
            bounds = f["clustering/bounds"][()]
            c = np.clip(check["progvar"][()], 0.0, 1.0)
            expected = np.clip(np.searchsorted(bounds, c, side="right") - 1, 0, nb_clusters - 1)
            assert np.array_equal(expected, check["progvar_cluster"][()])
            assert set(check["progvar_cluster"][()]) == {0, 1}

        else:
            assert "clustering" not in f and np.all(clusters == 0)


@pytest.mark.parametrize("network_type", ["MLP", "DeepONet", "DeepONetShift"])
def test_nnice_export_dt_var(tmp_path, network_type):
    os.chdir(tmp_path)
    write_h2_learning_database(tmp_path, dt_var=True)

    # DeepONet: branch on the state, trunk on log(dt), shift of log(dt) from the state (DeepONetShift)
    n_neurons = 3
    if network_type != "MLP":
        with open("networks_params.yaml") as file:
            params = yaml.safe_load(file)
        sub_networks = ["branch", "trunk", "shift"] if network_type == "DeepONetShift" else ["branch", "trunk"]
        params["networks_types"] = [network_type]
        params["clusters"]["cluster0"] = {"nb_units_in_layers_list": {k: [6] for k in sub_networks},
                                          "layers_activation_list": {k: ["tanh", "Id"] for k in sub_networks},
                                          "layers_type": {k: ["dense", "dense"] for k in sub_networks},
                                          "n_neurons": n_neurons}
        with open("networks_params.yaml", "w") as file:
            yaml.dump(params, file, default_flow_style=False)

    NN_manager().train_all_clusters()

    with h5py.File("MODELS/MODEL_TEST/nnice_model.h5", "r") as f:

        # Metadata: log(dt) last input
        meta = f["metadata"].attrs
        species_ANN = [s for s in meta["species_mechanism"] if s != "N2"]
        assert meta["dt_var"] and list(meta["input_names"]) == ["Temperature"] + species_ANN + ["dt"]
        assert list(meta["network_types"]) == [network_type]

        # Reference values recomputed from the file only
        check = f["check"]
        T, Y, dt = check["T"][()], check["Y"][()], check["dt"][()]
        cols = [list(meta["species_mechanism"]).index(s) for s in species_ANN]

        x_unscaled = np.column_stack([T, np.log(np.maximum(Y[:, cols], threshold)), np.log(dt)])
        assert np.allclose(x_unscaled, check["network_input_unscaled"][()], rtol=1.0e-13)
        assert len(np.unique(dt)) > 1

        grp = f["cluster_0"]
        network = grp["network"]
        x = (x_unscaled - grp["scaler_X/mean"][()]) / grp["scaler_X/std"][()]

        # MLP on [state, log dt]
        if network_type == "MLP":
            y = network_forward(network, x)

        # DeepONet: output k = sum_j b[k n_neurons + j] t[k n_neurons + j]
        else:
            assert network.attrs["n_neurons"] == n_neurons
            trunk_input = x[:, -1:]
            if network_type == "DeepONetShift":
                trunk_input = trunk_input + network_forward(network["shift"], x[:, :-1])
            b = network_forward(network["branch"], x[:, :-1])
            t = network_forward(network["trunk"], trunk_input)
            y = (b * t).reshape(len(x), len(species_ANN), n_neurons).sum(axis=2)

        y_t = grp["scaler_Y/mean"][()] + grp["scaler_Y/std"][()] * y
        assert np.allclose(x, check["network_input"][()], rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(y, check["network_output"][()], rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(np.exp(x_unscaled[:, 1:-1] + y_t), check["Y_ANN_new"][()], rtol=1.0e-12, atol=1.0e-20)
