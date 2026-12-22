"""
Test 53: relaxation of the HFRD perturbed states (augment_relaxation_steps, tools/hfrd.py, relax_state).

Hot states of an H2/air ignition (h2_learning_database.py), perturbed with perturb_state, then relaxed over 5 dt.
Check, with the increments |ln Y_k(t+dt) - ln Y_k(t)| of the radicals over one dt:
- without relaxation, the perturbed states have increments much larger than the simulated states (factor > 10);
- with relaxation, their increments are those of the simulated states (factor < 3);
- the relaxation conserves the mass fractions of elements and the enthalpy, and keeps most of the temperature
  perturbation (the slow variables stay displaced);
- if CVODE fails (forced failure), the relaxation is done again with atol = 1e-20; if it fails again, relax_state
  returns None.

Independent of the other tests.
"""
import numpy as np
import cantera as ct

from ai_reacting_flows.tools import hfrd
from ai_reacting_flows.tools.hfrd import hfrd_bounds, perturb_state, relax_state
from ai_reacting_flows.tools.utilities import get_elements_matrix
from h2_learning_database import ignition_states, mech_file

P = 101325.0            # [Pa]
DT = 5.0e-7             # Time step of the pairs [s]
N_RELAX = 5             # Relaxation [DT]
T_HOT = 1250.0          # States after the start of the ignition [K]
RADICALS = ["H", "O", "OH", "HO2", "H2O2"]


def states():
    """Hot simulated states (T, Y), their perturbations, and the Cantera gas, elements matrix and species."""
    gas = ct.Solution(mech_file)
    species, T, Y = ignition_states(n=100)
    elements_matrix = get_elements_matrix(gas)
    i_N2 = species.index("N2")
    bounds = hfrd_bounds(T, Y, elements_matrix, i_N2)

    simulated = []
    perturbed = []
    for i in range(len(T)):
        if T[i] < T_HOT:
            continue
        p = perturb_state(T[i], Y[i], bounds, elements_matrix, i_N2, np.random.default_rng(42 + i))
        if p is None:
            continue
        simulated.append((T[i], Y[i]))
        perturbed.append(p)

    return simulated, perturbed, gas, elements_matrix, species


def median_increment(gas, species, states_list):
    """Median over the states of the radical increments |ln Y_k(t+DT) - ln Y_k(t)| [-], one value per radical."""
    i_rad = [species.index(s) for s in RADICALS]
    increments = []
    for T, Y in states_list:
        _, Y_after = relax_state(gas, T, P, Y, DT)
        increments.append(np.abs(np.log(Y_after[i_rad]) - np.log(Y[i_rad])))
    return np.median(np.array(increments), axis=0)


def test_relaxation_removes_large_increments():
    simulated, perturbed, gas, _, species = states()
    assert len(perturbed) > 30

    relaxed = [relax_state(gas, T, P, Y, N_RELAX * DT) for T, Y in perturbed]

    inc_simulated = median_increment(gas, species, simulated)
    inc_perturbed = median_increment(gas, species, perturbed)
    inc_relaxed = median_increment(gas, species, relaxed)

    assert np.all(inc_perturbed > 10.0 * inc_simulated)
    assert np.all(inc_relaxed < 3.0 * inc_simulated)


def test_relaxation_conservation():
    simulated, perturbed, gas, elements_matrix, _ = states()

    kept_T = []
    for (T0, Y0), (T, Y) in zip(simulated, perturbed):

        gas.TPY = T, P, Y
        h = gas.enthalpy_mass
        T_relax, Y_relax = relax_state(gas, T, P, Y, N_RELAX * DT)

        # Elements and enthalpy [J/kg] conserved (adiabatic constant pressure reactor)
        np.testing.assert_allclose(elements_matrix @ Y_relax, elements_matrix @ Y, rtol=1e-8)
        assert abs(gas.enthalpy_mass - h) < 1e-6 * abs(h) + 1.0

        # Temperature perturbation kept: relaxed perturbed state vs simulated state relaxed over the same time
        T0_relax, _ = relax_state(gas, T0, P, Y0, N_RELAX * DT)
        kept_T.append((T_relax - T0_relax) / (T - T0))

    assert np.median(kept_T) > 0.9


def failing_reactor_net(nb_failures):
    """ReactorNet of Cantera whose nb_failures first instances fail in advance, as CVODE on a stiff state."""
    count = {"created": 0}

    class FailingReactorNet(ct.ReactorNet):
        def __init__(self, reactors):
            super().__init__(reactors)
            count["created"] += 1
            self.fails = count["created"] <= nb_failures

        def advance(self, time):
            if self.fails:
                raise ct.CanteraError("forced CVODE failure")
            return super().advance(time)

    return FailingReactorNet


def test_relaxation_failure(monkeypatch):
    _, perturbed, gas, _, _ = states()
    T, Y = perturbed[0]

    # Reference: relaxation with atol = 1e-20
    gas.TPY = T, P, Y
    sim = ct.ReactorNet([ct.IdealGasConstPressureReactor(gas)])
    sim.atol = 1.0e-20
    sim.advance(N_RELAX * DT)
    T_ref, Y_ref = gas.T, gas.Y.copy()

    # One failure: relaxation done again with atol = 1e-20
    monkeypatch.setattr(hfrd.ct, "ReactorNet", failing_reactor_net(1))
    T_relax, Y_relax = relax_state(gas, T, P, Y, N_RELAX * DT)
    np.testing.assert_allclose(T_relax, T_ref, rtol=1e-12)
    np.testing.assert_allclose(Y_relax, Y_ref, rtol=1e-10, atol=1e-30)

    # Two failures: None
    monkeypatch.setattr(hfrd.ct, "ReactorNet", failing_reactor_net(2))
    assert relax_state(gas, T, P, Y, N_RELAX * DT) is None
