#!/bin/bash
# Seed study: the training of networks_params.yaml repeated with several seeds at once, one run per GPU of one node of
# orion, each run tested with nn_testing.yaml on NB_TEST_RANKS MPI ranks: sbatch ann_training_multi_gpu.sh from the case
# folder, in the Python environment of the repository (and with the MPI modules loaded).
# The run of seed s is in RUNS/seed_<s>/, with a copy of networks_params.yaml (learning.seed set to s) and of
# nn_testing.yaml (models_folder set to the model of the run), and links to the databases of the case (all the folders
# FLAMELETS_DTB_*: networks_params.yaml and nn_testing.yaml may read different ones): its model is in
# RUNS/seed_<s>/MODELS/, its tests in RUNS/seed_<s>/TESTING_<model>/, its outputs in training.out and testing.out.
# At the end, RUNS/seed_study_summary.yaml: errors of the tests of each run, and median, min, max over the runs
# (seed_study_summary.py, can be rerun alone). RUNS/seed_<s>/ is overwritten if it exists (new_model_folder: true).
# The tests alone can be run again on the trained models with seed_study_testing.sh.
#SBATCH -J PYTHON_C2H5OH_bench_seed_study  # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 32                        # Number of tasks: NB_TEST_RANKS MPI ranks for the tests of each run
#SBATCH --mem=64G                    # Memory of the job: all the trainings, then all the tests, at the same time
#SBATCH -p gpgpu                     # GPU partition (4 GPUs per node)
#SBATCH --gres=gpu:4                 # Number of GPUs
#SBATCH -t 0-10:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH --wckey vkm03001             # Project ID

set -x

NB_GPUS=4                            # GPUs of the job (--gres above)
SEEDS="1 2 3 4"                      # One run per seed, run i on GPU (i-1) % NB_GPUS (more runs than GPUs: several per GPU)
NB_TEST_RANKS=8                      # MPI ranks of the tests of each run (number of runs x NB_TEST_RANKS <= tasks -n above)

# CPU threads of each training (the node is shared by the runs)
export OMP_NUM_THREADS=4

# GPUs seen by the job
nvidia-smi

CASE=$SLURM_SUBMIT_DIR

# The seed of each run is written in the line learning.seed of networks_params.yaml
if ! grep -q '^ *seed:' $CASE/networks_params.yaml; then
    echo "networks_params.yaml has no line 'seed:' in learning: add 'seed: null'" >&2
    exit 1
fi

# Model of each run: MODEL_<model_name_suffix of networks_params.yaml>
MODEL=MODEL_$(sed -n 's/^model_name_suffix: *\([^ #]*\).*/\1/p' $CASE/networks_params.yaml)

# One folder per seed, all trained at the same time, each tested after its training on CPU (the runs share the
# tasks of the job: no binding of the ranks to cores, otherwise the tests of all the runs use the same cores)
i=0
for seed in $SEEDS; do
    run=$CASE/RUNS/seed_$seed
    mkdir -p $run
    cp $CASE/ann_model_learning.py $CASE/ann_model_testing.py $run/
    sed 's/^\( *seed:\) *[^ #]*/\1 '$seed'/' $CASE/networks_params.yaml > $run/networks_params.yaml
    sed 's/^models_folder: *[^ #]*/models_folder: '$MODEL'/' $CASE/nn_testing.yaml > $run/nn_testing.yaml
    for database in $CASE/FLAMELETS_DTB_*/; do
        ln -sfn ${database%/} $run/
    done

    (cd $run && CUDA_VISIBLE_DEVICES=$(( i % NB_GPUS )) python ann_model_learning.py > training.out 2>&1 \
             && mpirun -n $NB_TEST_RANKS --bind-to none python ann_model_testing.py > testing.out 2>&1) &
    i=$(( i + 1 ))
done

# End of all the runs
wait

# Errors of the tests over the seeds
python seed_study_summary.py
