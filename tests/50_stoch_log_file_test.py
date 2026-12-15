"""
Test 50: log file of the stochastic reactors (generate_stochastic_database).

Checks, on a short run (20 particles, 3 steps):
- what rank 0 prints is written to STOCH_DTB_<suffix>/generation.log, from the header to the CPU costs;
- the standard output is given back to the terminal at the end of the run.

Independent of the other tests.
"""
import os
import sys

import oyaml as yaml

from ai_reacting_flows.stochastic_reactors_data_gen.main import generate_stochastic_database

import DummyComm as dc
from h2_stoch_database import data_gen_parameters


def test_stoch_log_file(tmp_path):
    os.chdir(tmp_path)

    # Short run of the H2 database of tests 01-04, mixing pairs drawn
    params = dict(data_gen_parameters, results_folder_suffix="LOG_TEST", read_mixing=False,
                  time_max=1.5e-5, automatic_termination=False)
    params["inlets"] = {name: dict(inlet, nb_particles=10) for name, inlet in params["inlets"].items()}
    with open("dtb_params.yaml", "w") as file:
        yaml.dump(params, file, default_flow_style=False)

    stdout = sys.stdout
    generate_stochastic_database(dc.DummyComm())
    assert sys.stdout is stdout

    with open("STOCH_DTB_LOG_TEST/generation.log", "r") as file:
        log = file.read()
    assert "SIMULATION OF STOCHASTIC PARTICLES" in log
    assert "Current physical time" in log
    assert "END OF SIMULATION" in log
