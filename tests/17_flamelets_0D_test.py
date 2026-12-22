"""
Test 17: 0D reactors of the flamelets database with CVODE time steps.

Computes a few H2/air 0D reactors with DatabaseFlamelets.compute_0d_reactors and
solve_mode = dt_cvode, storing one CVODE step out of 5 (cvode_stride).
Check: the reactors are computed without error and the stored states have a progress
variable in [0, 1]. With T_eq_tolerance [K], each reactor ends when its temperature is within
T_eq_tolerance of the HP equilibrium temperature of its initial mixture, and rich NH3 reactors, which
cross the equilibrium temperature on the ignition front, end after their temperature overshoot.
With dT_tolerance [K], they end only when their temperature changes by less than dT_tolerance over time_step, after
they have cooled down through the equilibrium temperature.
With skip_initial_state, the initial mixture of each reactor is not stored, the other states are unchanged.
With augment_data, the perturbed states have mass fractions of elements in the range of the flamelet states, and
a temperature and a mass fraction of N2 within 1/8 of their range in the flamelet states from their flamelet state.
With augment_relaxation_steps n, the perturbed states are those without relaxation advanced with Cantera over n
time steps; a perturbed state whose relaxation fails is dropped, the others are unchanged.
With pyrolysis, the reactors start from the pure fuel, have reactor type 3, and their test conditions
(sim_test_0D_pyro.csv) are read as conditions of the 0D_pyrolysis tests; augmentation works with ignition and
pyrolysis reactors together.

Independent of the other tests.
"""
import os
import numpy as np
import cantera as ct
from ai_reacting_flows.flmts_reactors_data_gen import database_flmts
from ai_reacting_flows.flmts_reactors_data_gen.database_flmts import DatabaseFlamelets
from ai_reacting_flows.tools.utilities import get_elements_matrix
from ai_reacting_flows.ann_model_generation.NN_testing import read_conditions_file

import DummyComm as dc

# Mechanism file
mech_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/chemical_mechanisms/mech_H2.yaml")

params = {"mech_file": mech_file, "fuel": ["H2"], "time_step": 1.0e-6, "include_zerod": True,
          "include_oned_prem": False, "include_oned_diff": False, "augment_dataset": False,
          "results_folder_suffix": "TEST", "dtb_file": "solutions.h5", "pressure": 101325.0, "pv_species": ["H2O"]}

zerod_params = {"phi_bounds": [0.6, 1.0], "T0_bounds": [1200.0, 1400.0], "n_samples": 5,
                "max_sim_time": 1.0e-4, "solve_mode": "dt_cvode", "cvode_stride": 5}


def test_flamelets_0D_dt_cvode(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    dtb = DatabaseFlamelets(params, dc.DummyComm())
    dtb.compute_0d_reactors(zerod_params)

    progvar = dtb.df["Progress_variable"].to_numpy()
    assert progvar.size > 0
    assert np.all((progvar >= 0.0) & (progvar <= 1.0 + 1.0e-6))


def test_flamelets_0D_T_eq_tolerance(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    T_eq_tolerance = 20.0
    dtb = DatabaseFlamelets(params, dc.DummyComm())
    # Every CVODE step stored, so that the last stored state is the one that ends the reactor
    dtb.compute_0d_reactors(dict(zerod_params, max_sim_time=1.0e-1, cvode_stride=1, T_eq_tolerance=T_eq_tolerance))

    # Last state of each reactor within T_eq_tolerance of the equilibrium of its initial state, not the one before
    gas = ct.Solution(mech_file)
    for _, sim in dtb.df.groupby("Simulation number"):
        gas.TPY = sim["Temperature"].iloc[0], 101325.0, sim[gas.species_names].iloc[0].to_numpy()
        gas.equilibrate("HP")
        assert abs(sim["Temperature"].iloc[-1] - gas.T) <= T_eq_tolerance
        assert abs(sim["Temperature"].iloc[-2] - gas.T) > T_eq_tolerance


def test_flamelets_0D_rich_overshoot(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    # Rich NH3/air: T rises about 50 K per step on the ignition front through T_eq, up to an overshoot of about 100 K.
    # A tolerance of 30 K alone would end all reactors on the front
    mech_nh3 = os.path.join(os.path.dirname(mech_file), "mech_nh3_noArHe.yaml")
    params_nh3 = dict(params, mech_file=mech_nh3, fuel=["NH3"])
    zerod_rich = {"phi_bounds": [1.2, 1.3], "T0_bounds": [1900.0, 2000.0], "n_samples": 4, "max_sim_time": 2.0e-3,
                  "solve_mode": "dt_cfd", "T_eq_tolerance": 30.0}
    dtb = DatabaseFlamelets(params_nh3, dc.DummyComm())
    dtb.compute_0d_reactors(zerod_rich)

    for _, sim in dtb.df.groupby("Simulation number"):
        T = sim["Temperature"].to_numpy()
        assert np.argmax(T) < len(T) - 1
    n_states = dtb.df.groupby("Simulation number").size()

    # With T_eq_tolerance alone the reactors end while cooling down through T_eq (about 0.2 K per step); with
    # dT_tolerance they end later, at rest
    dT_tolerance = 0.01
    dtb = DatabaseFlamelets(params_nh3, dc.DummyComm())
    dtb.compute_0d_reactors(dict(zerod_rich, max_sim_time=5.0e-3, T_eq_tolerance=2.0, dT_tolerance=dT_tolerance))

    for number, sim in dtb.df.groupby("Simulation number"):
        T = sim["Temperature"].to_numpy()
        assert abs(T[-1] - T[-2]) <= dT_tolerance
        assert len(T) > 2 * n_states[number]


def test_flamelets_0D_skip_initial_state(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    zerod_cfd = dict(zerod_params, solve_mode="dt_cfd")

    dtb = DatabaseFlamelets(params, dc.DummyComm())
    dtb.compute_0d_reactors(zerod_cfd)
    df_all = dtb.df

    dtb = DatabaseFlamelets(params, dc.DummyComm())
    dtb.compute_0d_reactors(dict(zerod_cfd, skip_initial_state=True))
    df_skip = dtb.df

    # Same states without the first one of each reactor (the initial mixture, at T0 of sim_train_0D.csv)
    for number, sim in df_all.groupby("Simulation number"):
        sim_skip = df_skip[df_skip["Simulation number"] == number]
        assert np.array_equal(sim_skip.to_numpy(), sim.iloc[1:].to_numpy())
        assert sim_skip["Temperature"].iloc[0] != dtb.df_ODE_0D["T0"].iloc[int(number)]


def test_flamelets_0D_augmentation_elements(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    dtb = DatabaseFlamelets(params, dc.DummyComm())
    dtb.compute_0d_reactors(dict(zerod_params, solve_mode="dt_cfd"))
    dtb.augment_data()

    # Mass fractions of elements (C, H, O, N) of the flamelet states and of the perturbed states
    gas = ct.Solution(mech_file)
    elements_matrix = get_elements_matrix(gas)
    Z_el_flamelet = dtb.df_flamelet[gas.species_names].to_numpy(dtype=float) @ elements_matrix.T
    Z_el_augmented = dtb.df_augmented[gas.species_names].to_numpy(dtype=float) @ elements_matrix.T

    # Some perturbed states are kept, others are rejected, and those kept are in the range of the flamelet states
    # (1 % margin)
    assert 0 < len(dtb.df_augmented) < len(dtb.df_flamelet)
    assert np.all(Z_el_augmented >= 0.99 * Z_el_flamelet.min(axis=0))
    assert np.all(Z_el_augmented <= 1.01 * Z_el_flamelet.max(axis=0))

    # Temperature [K] changed by at most 1/8 of the range of temperature of the flamelet states
    T_flamelet = dtb.df_flamelet["Temperature"].to_numpy(dtype=float)
    dT = dtb.df_augmented["Temperature"].to_numpy(dtype=float) - T_flamelet[dtb.df_augmented.index]
    assert np.all(np.abs(dT) <= (T_flamelet.max() - T_flamelet.min()) / 8.0)
    assert np.abs(dT).max() > 0.0

    # Same for the mass fraction of N2 [-], and the mass fractions sum to 1
    Y_N2_flamelet = dtb.df_flamelet["N2"].to_numpy(dtype=float)
    dY_N2 = dtb.df_augmented["N2"].to_numpy(dtype=float) - Y_N2_flamelet[dtb.df_augmented.index]
    assert np.all(np.abs(dY_N2) <= (Y_N2_flamelet.max() - Y_N2_flamelet.min()) / 8.0)
    assert np.allclose(dtb.df_augmented[gas.species_names].to_numpy(dtype=float).sum(axis=1), 1.0)


def test_flamelets_0D_augmentation_relaxation(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    # Augmentation without and with relaxation over 2 time steps (same random draws)
    nb_relax = 2
    augmented = {}
    for n in [0, nb_relax]:
        dtb = DatabaseFlamelets(dict(params, augment_relaxation_steps=n), dc.DummyComm())
        dtb.compute_0d_reactors(dict(zerod_params, solve_mode="dt_cfd"))
        dtb.augment_data()
        augmented[n] = dtb.df_augmented

    assert len(augmented[0]) > 0
    assert np.array_equal(augmented[0].index, augmented[nb_relax].index)

    # Relaxed state: perturbed state advanced with Cantera over nb_relax time steps, enthalpy [J/kg] of the state
    gas = ct.Solution(mech_file)
    for (_, row_u), (_, row_r) in zip(augmented[0].iterrows(), augmented[nb_relax].iterrows()):
        gas.TPY = row_u["Temperature"], row_u["Pressure"], row_u[gas.species_names].to_numpy(dtype=float)
        sim = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas)])
        sim.advance(nb_relax * params["time_step"])
        np.testing.assert_allclose(row_r["Temperature"], gas.T, rtol=1e-6)
        np.testing.assert_allclose(row_r[gas.species_names].to_numpy(dtype=float), gas.Y, rtol=1e-4, atol=1e-10)
        np.testing.assert_allclose(row_r["enthalpy"], gas.enthalpy_mass, rtol=1e-6, atol=1.0)


def test_flamelets_0D_augmentation_relaxation_failure(tmp_path, monkeypatch):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")
    params_relax = dict(params, augment_relaxation_steps=2)

    # Augmentation with relaxation
    dtb = DatabaseFlamelets(params_relax, dc.DummyComm())
    dtb.compute_0d_reactors(dict(zerod_params, solve_mode="dt_cfd"))
    dtb.augment_data()
    reference = dtb.df_augmented

    # Same augmentation, relaxation failing for the perturbed states above T_FAIL [K]
    T_FAIL = 2000.0
    relax_state = database_flmts.relax_state

    def failing_relax_state(gas, T, P, Y, time):
        if T > T_FAIL:
            return None
        return relax_state(gas, T, P, Y, time)

    monkeypatch.setattr(database_flmts, "relax_state", failing_relax_state)
    dtb = DatabaseFlamelets(params_relax, dc.DummyComm())
    dtb.compute_0d_reactors(dict(zerod_params, solve_mode="dt_cfd"))
    dtb.augment_data()
    augmented = dtb.df_augmented

    # Failed states dropped, the others unchanged
    dtb0 = DatabaseFlamelets(params, dc.DummyComm())
    dtb0.compute_0d_reactors(dict(zerod_params, solve_mode="dt_cfd"))
    dtb0.augment_data()
    unrelaxed = dtb0.df_augmented
    failed = unrelaxed.index[unrelaxed["Temperature"] > T_FAIL]
    assert 0 < len(failed) < len(unrelaxed)
    assert np.array_equal(augmented.index, reference.index.difference(failed))
    np.testing.assert_array_equal(augmented.to_numpy(), reference.loc[augmented.index].to_numpy())


def test_flamelets_0D_pyrolysis(tmp_path):
    os.chdir(tmp_path)
    os.mkdir("FLAMELETS_DTB_TEST")

    # NH3 pyrolysis, as the 0D_pyrolysis tests of NNTesting
    mech_nh3 = os.path.join(os.path.dirname(mech_file), "mech_nh3_noArHe.yaml")
    params_nh3 = dict(params, mech_file=mech_nh3, fuel=["NH3"], include_zerod_pyro=True)
    zerod_pyro_params = {"T0_bounds": [1800.0, 2000.0], "n_samples": 5, "max_sim_time": 2.0e-5, "solve_mode": "dt_cfd"}

    dtb = DatabaseFlamelets(params_nh3, dc.DummyComm())
    dtb.compute_0d_reactors(zerod_pyro_params, pyrolysis=True)

    # Reactor type 3, first state of each reactor: pure NH3 at a T0 in the bounds
    assert np.all(dtb.df["reactor_type"] == 3)
    for _, sim in dtb.df.groupby("Simulation number"):
        assert sim["NH3"].iloc[0] == 1.0
        assert 1800.0 <= sim["Temperature"].iloc[0] <= 2000.0

    # Test conditions: one T0 per test reactor, as parameters of the 0D_pyrolysis tests
    conditions = read_conditions_file("FLAMELETS_DTB_TEST/sim_test_0D_pyro.csv", "0D_pyrolysis")
    assert len(conditions) == 1
    assert list(conditions[0].keys()) == ["T0"]
    assert os.path.isfile("FLAMELETS_DTB_TEST/0D_pyro_trajectories.png")

    # Augmentation with ignition (type 0) and pyrolysis (type 3) reactors: a perturbed state keeps its reactor type
    dtb = DatabaseFlamelets(params_nh3, dc.DummyComm())
    dtb.compute_0d_reactors({"phi_bounds": [0.8, 1.0], "T0_bounds": [1800.0, 2000.0], "n_samples": 5,
                             "max_sim_time": 2.0e-5, "solve_mode": "dt_cfd"})
    dtb.compute_0d_reactors(zerod_pyro_params, pyrolysis=True)
    dtb.augment_data()

    assert set(dtb.df_augmented["reactor_type"]) == {0, 3}
    assert np.array_equal(dtb.df_augmented["reactor_type"].to_numpy(),
                          dtb.df_flamelet["reactor_type"].to_numpy()[dtb.df_augmented.index])
