"""
Test 35: check of the inputs of the stochastic reactors (generate_stochastic_database).

Checks:
- an unknown mixing_model raises a ValueError naming the valid models. The check is done by all MPI ranks
  (DummyComm here), so that no rank waits for a rank that stopped;
- an inputs file with another name than dtb_params.yaml (params_file) is read, and copied as dtb_params.yaml in
  the results folder (short run: 20 particles, 3 steps).

Independent of the other tests.
"""
import os

import oyaml as yaml
import pytest

from ai_reacting_flows.stochastic_reactors_data_gen.main import generate_stochastic_database

import DummyComm as dc
from h2_stoch_database import data_gen_parameters


def test_unknown_mixing_model(tmp_path):
    os.chdir(tmp_path)

    # Only the mixing model is read before the check
    with open("dtb_params.yaml", "w") as file:
        yaml.dump({"mixing_model": "CURLL"}, file)

    with pytest.raises(ValueError, match="mixing_model must be one of"):
        generate_stochastic_database(dc.DummyComm())


def test_other_params_file(tmp_path):
    os.chdir(tmp_path)

    # Short run of the H2 database of tests 01-04, mixing pairs drawn
    params = dict(data_gen_parameters, results_folder_suffix="PARAMS_FILE_TEST", read_mixing=False,
                  time_max=1.5e-5, automatic_termination=False)
    params["inlets"] = {name: dict(inlet, nb_particles=10) for name, inlet in params["inlets"].items()}
    with open("other_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    generate_stochastic_database(dc.DummyComm(), "other_params.yaml")

    with open("STOCH_DTB_PARAMS_FILE_TEST/dtb_params.yaml", "r") as file:
        assert yaml.safe_load(file) == params
