import os
import sys
import oyaml as yaml

import shutil
from time import perf_counter

from ai_reacting_flows.stochastic_reactors_data_gen.particles_cloud import ParticlesCloud

from ai_reacting_flows.tools.utilities import PRINT

import h5py

from mpi4py import MPI

h5py.get_config().mpi

# Mixing models of ParticlesCloud
MIXING_MODELS = ["CURL", "CURL_MODIFIED", "CURL_MODIFIED_DD", "EMST_SIMPLIFIED", "EMST_POPE"]


class Tee:
    """Text written to several streams (here the terminal and the log file of the run)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def generate_stochastic_database(comm : 'MPI.Comm', params_file="dtb_params.yaml"):
    """Stochastic reactors from the inputs params_file of the current folder (default dtb_params.yaml, another name
    to keep several runs of one case, e.g. with ANN chemistry). The inputs are copied to
    STOCH_DTB_<results_folder_suffix>/dtb_params.yaml. What rank 0 prints is also written to
    STOCH_DTB_<results_folder_suffix>/generation.log."""

    # Initial computation time
    t_ini = perf_counter()

    rank = comm.Get_rank()

    run_folder = os.getcwd()
    with open(os.path.join(run_folder, params_file), "r") as file:
        data_gen_parameters = yaml.safe_load(file)

    #==========================================================================
    # CATCHING SOME INPUT ERRORS
    #==========================================================================

    # Mixing model (checked on all ranks: they all stop on the same error, none waits for the others)
    if data_gen_parameters["mixing_model"] not in MIXING_MODELS:
        raise ValueError(f"mixing_model must be one of {MIXING_MODELS}, got {data_gen_parameters['mixing_model']}")

    # Data augmentation of the X, Y pairs of the database
    if data_gen_parameters.get("augment_dataset", False) and not data_gen_parameters["build_ml_dtb"]:
        raise ValueError("augment_dataset requires build_ml_dtb: true")


    #==========================================================================
    # INITIALIZING RUN
    #==========================================================================

    if rank==0:

        # Remove existing results dir if already exists
        results_folder = "STOCH_DTB_" + data_gen_parameters["results_folder_suffix"]
        folder_removed = os.path.isdir(results_folder)
        if folder_removed:
            shutil.rmtree(results_folder)
        os.mkdir(results_folder)

        # What rank 0 prints also written to the log file of the run
        terminal = sys.stdout
        log_file = open(f"{results_folder}/generation.log", "w")
        sys.stdout = Tee(terminal, log_file)

        PRINT("")
        PRINT(60 * "=")
        PRINT(" SIMULATION OF STOCHASTIC PARTICLES ")
        PRINT(60 * "=")
        if folder_removed:
            PRINT("WARNING: existing results directory has been removed. \n")

        # Copying input files to results folder to document run
        shutil.copy(data_gen_parameters["mech_file"], results_folder)


    # Particle cloud initialization
    particle_cloud = ParticlesCloud(data_gen_parameters, comm)

    #==============================================================================
    # PARTICLE CLOUD TIME MARCHING
    #==============================================================================

    # Initializations
    dt = data_gen_parameters["time_step"]
    
    while (particle_cloud.time<data_gen_parameters["time_max"] and (not particle_cloud.stats_converged)):
        
        # Advancing particles state by one dt
        dt = particle_cloud.dt[particle_cloud.iteration]    # to account for possible multi-dt
        particle_cloud.advance_time(dt)

    # Augment dataset with HFRD method (perturbed states of the X, Y pairs of the database)
    if data_gen_parameters.get("augment_dataset", False):
        if rank==0:
            PRINT(" >>> Data augmentation")
        particle_cloud.augment_data()

    # End of simulation operations
    if rank==0:

        # Save mean trajectories
        if data_gen_parameters["calc_mean_traj"]:
            particle_cloud.write_trajectories()
            shutil.move("./mean_trajectories.h5", results_folder + "/mean_trajectories.h5")

        # Plot some statistics on particles
        particle_cloud.plot_stats()


    #==============================================================================
    # ENDING THE SIMULATION
    #==============================================================================

    # End computation time
    t_end = perf_counter()

    if rank==0:

        # Copy of the input parameters in the results folder (rank 0 only: one writer of the file)
        shutil.copy(os.path.join(run_folder, params_file), f"{run_folder:s}/STOCH_DTB_{data_gen_parameters['results_folder_suffix']}/dtb_params.yaml")

        #  End of simulation printing
        PRINT("")
        PRINT("END OF SIMULATION")
        PRINT("CPU costs:")
        PRINT(f"Total CPU time of simulation: {t_end-t_ini:4.3f} s")
        PRINT(f"  >> Cumulated time spent in simulation for diffusion: {particle_cloud.timings['Diffusion'].sum():5.4f} s")
        PRINT(f"  >> Cumulated time spent in simulation for reactions: {particle_cloud.timings['Reaction'].sum():5.4f} s")
        PRINT(f"  >> Cumulated time spent in simulation for trajectories averaging: {particle_cloud.timings['MeanTraj'].sum():5.4f} s")
        PRINT(f"  >> Cumulated time spent in simulation for writing results: {particle_cloud.timings['Writing'].sum():5.4f} s")
        PRINT(f"  >> Cumulated time spent in simulation for plotting results: {particle_cloud.timings['Plotting'].sum():5.4f} s")
        PRINT("")

        # End of the log file
        sys.stdout = terminal
        log_file.close()