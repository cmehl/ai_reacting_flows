import sys

from mpi4py import MPI
from ai_reacting_flows.stochastic_reactors_data_gen.main import generate_stochastic_database

# Inputs: dtb_params.yaml, or the file given as argument (dtb_params_ann.yaml: chemistry with the ANN)
# mpirun -n X python generate_stoch_dtb.py [inputs file]
params_file = sys.argv[1] if len(sys.argv) > 1 else "dtb_params.yaml"

# MPI world communicator
comm = MPI.COMM_WORLD

# Call to database generation function
generate_stochastic_database(comm, params_file)
