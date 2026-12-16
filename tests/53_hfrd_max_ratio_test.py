"""
Test 53: HFRD perturbation with a largest ratio Y_k^new / Y_k (augment_max_ratio, tools/hfrd.py).

States of an H2/air ignition (h2_learning_database.py), perturbed with perturb_state.
Check:
- with a ratio larger than all the changes of the power law, the perturbed states are those without ratio;
- with max_ratio r, the ratios Y_k^new / Y_k of the species other than N2 differ by at most a factor r^2 (they are in
  [1/r, r] before the normalisation, which multiplies all of them by the same factor);
- the range is reduced, not clipped: the ln Y_k changes of the trace species are spread in the reduced range, not
  piled at its bounds;
- a ratio not larger than 1 is refused.

Independent of the other tests.
"""
import numpy as np
import cantera as ct
import pytest

from ai_reacting_flows.tools.hfrd import hfrd_bounds, perturb_state
from ai_reacting_flows.tools.utilities import get_elements_matrix
from h2_learning_database import ignition_states, mech_file


def perturbed_states(max_ratio):
    """States of the ignition and their perturbations (None if no draw accepted), one generator per state."""
    gas = ct.Solution(mech_file)
    species, T, Y = ignition_states(n=100)
    elements_matrix = get_elements_matrix(gas)
    i_N2 = species.index("N2")
    bounds = hfrd_bounds(T, Y, elements_matrix, i_N2)
    perturbed = [perturb_state(T[i], Y[i], bounds, elements_matrix, i_N2, np.random.default_rng(42 + i), max_ratio)
                 for i in range(len(T))]
    return species, Y, perturbed


def test_large_ratio_is_no_limit():
    _, _, without = perturbed_states(None)
    _, _, with_ratio = perturbed_states(1.0e30)
    assert sum(p is not None for p in without) > 0
    for p_without, p_with in zip(without, with_ratio):
        assert (p_without is None) == (p_with is None)
        if p_without is not None:
            assert p_without[0] == p_with[0]
            np.testing.assert_allclose(p_with[1], p_without[1], rtol=1e-12, atol=1e-300)


def test_ratio_range():
    r = 2.0
    species, Y, perturbed = perturbed_states(r)
    others = [k for k, s in enumerate(species) if s != "N2"]

    changes = []
    for Y_old, p in zip(Y, perturbed):
        if p is None:
            continue
        present = [k for k in others if Y_old[k] > 1.0e-12]
        log_ratio = np.log(p[1][present] / Y_old[present])

        # Same normalisation factor for all species: spread of the ratios at most r^2
        assert log_ratio.max() - log_ratio.min() <= 2.0 * np.log(r) + 1.0e-10

        # Changes of the trace species (range reduced to ln r), relative to the major species O2
        traces = [k for k in present if np.log(Y_old[k]) / 10.0 < -np.log(r)]
        changes.extend(np.log(p[1][traces] / Y_old[traces]) - np.log(p[1][species.index("O2")] / Y_old[species.index("O2")]))

    # Spread in the reduced range, not piled at its bounds
    changes = np.abs(np.array(changes))
    assert len(changes) > 100
    assert np.mean(changes > 0.99 * np.log(r)) < 0.1


@pytest.mark.parametrize("r", [1.0, 0.5])
def test_ratio_refused(r):
    with pytest.raises(ValueError, match="augment_max_ratio"):
        perturbed_states(r)
