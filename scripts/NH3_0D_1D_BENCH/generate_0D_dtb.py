import sys

from mpi4py import MPI
from ai_reacting_flows.flmts_reactors_data_gen.main import generate_flmts_database

# Inputs: dtb_params_flmts.yaml, or the file given as argument (dtb_params_flmts_aug.yaml: augmented database)
# mpirun -n X python generate_0D_dtb.py [inputs file]
params_file = sys.argv[1] if len(sys.argv) > 1 else "dtb_params_flmts.yaml"

# MPI world communicator
comm = MPI.COMM_WORLD

# Call to database generation function
generate_flmts_database(comm, params_file)
