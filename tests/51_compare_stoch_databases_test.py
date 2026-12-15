"""
Test 51: comparison of stochastic reactors databases with a reference (compare_stoch_databases).

Short runs of the H2 database of tests 01-04 (20 particles, 20 steps), all with the mixing of the first one
(reference), compared in one call with the reference.
Checks:
- rerun of the reference (same mixing): all errors are 0;
- run with frozen chemistry (T_threshold above all temperatures): particle-wise and mean curve errors are positive,
  and the conditional means differ;
- the plots and errors.yaml (one block per label) are written.

Independent of the other tests.
"""
import os
import shutil

import numpy as np
import oyaml as yaml

from ai_reacting_flows.stochastic_reactors_data_gen.main import generate_stochastic_database
from ai_reacting_flows.stochastic_reactors_data_gen.compare_databases import compare_stoch_databases, mean_evolution

import DummyComm as dc
from h2_stoch_database import data_gen_parameters

variables = ["Temperature", "H2", "OH"]


def run(suffix, **changes):
    """Short run in STOCH_DTB_<suffix> of the current folder."""

    params = dict(data_gen_parameters, results_folder_suffix=suffix, time_max=1.0e-4, automatic_termination=False,
                  **changes)
    params["inlets"] = {name: dict(inlet, nb_particles=10) for name, inlet in params["inlets"].items()}
    with open("dtb_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)
    generate_stochastic_database(dc.DummyComm())


def test_compare_stoch_databases(tmp_path):
    os.chdir(tmp_path)

    # Reference (mixing drawn), then the same case and frozen chemistry with its mixing
    run("REF", read_mixing=False)
    for name in ["pairs_list.pkl", "CURL_rate_list.pkl"]:
        shutil.copy(f"STOCH_DTB_REF/{name}", ".")
    run("SAME", read_mixing=True)
    run("FROZEN", read_mixing=True, T_threshold=5000.0)

    databases = [{"folder": "STOCH_DTB_REF", "label": "ref"},
                 {"folder": "STOCH_DTB_SAME", "label": "same"},
                 {"folder": "STOCH_DTB_FROZEN", "label": "frozen"}]
    errors = compare_stoch_databases(databases, variables, 10, "cmp")
    assert list(errors.keys()) == ["same", "frozen"]

    # Same run: no error
    for var in variables:
        assert errors["same"]["particle_errors"][var]["max"] == 0.0
        assert errors["same"]["mean_curve_errors"][var] == 0.0
    for element in errors["same"]["element_drift_max"]:
        assert errors["same"]["element_drift_max"][element] == 0.0
    assert "Y_C" not in errors["same"]["element_drift_max"]   # No carbon in H2/air

    # Frozen chemistry: errors
    for var in variables:
        assert errors["frozen"]["particle_errors"][var]["max"] > 0.0
        assert errors["frozen"]["mean_curve_errors"][var] > 0.0

    for name in ["errors.yaml", "particle_error_Temperature.png", "mean_OH.png", "conditional_H2.png",
                 "element_drift_Y_O.png"]:
        assert os.path.isfile(f"cmp/{name}")

    _, _, cond_ref = mean_evolution("STOCH_DTB_REF", variables, 10)
    _, _, cond_frozen = mean_evolution("STOCH_DTB_FROZEN", variables, 10)
    assert not np.allclose(cond_ref["OH"], cond_frozen["OH"], equal_nan=True)
