#!/bin/bash
# Seed study on CPU: the training of networks_params.yaml repeated with several seeds at once on one node of orion,
# each run trained with NB_CPUS_PER_RUN threads, then tested with nn_testing.yaml on NB_CPUS_PER_RUN MPI ranks:
# sbatch ann_training_multi_cpu.sh from the case folder, in the Python environment of the repository (and with the MPI
# modules loaded). Same runs as ann_training_multi_gpu.sh (see there): RUNS/seed_<s>/ with copies of the inputs and
# links to the databases, model in RUNS/seed_<s>/MODELS/, tests in RUNS/seed_<s>/TESTING_<model>/, outputs in
# training.out and testing.out, and at the end RUNS/seed_study_summary.yaml (seed_study_summary.py).
# RUNS/seed_<s>/ is overwritten if it exists (new_model_folder: true).
#SBATCH -J PYTHON_C2H5OH_bench_seed_study_cpu  # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 32                        # Number of tasks: NB_CPUS_PER_RUN cores for each run
#SBATCH --mem=64G                    # Memory of the job: all the trainings, then all the tests, at the same time
#SBATCH -t 1-00:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH -q normal                    # Class Job
#SBATCH --wckey vkm03001             # Project ID

set -x
ulimit -s unlimited

SEEDS="1 2 3 4"                      # One run per seed
NB_CPUS_PER_RUN=8                    # Threads of the training and MPI ranks of the tests of each run (number of runs x NB_CPUS_PER_RUN <= tasks -n above)

# Threads of PyTorch of each training (no GPU on the node: training on CPU)
export OMP_NUM_THREADS=$NB_CPUS_PER_RUN

CASE=$SLURM_SUBMIT_DIR

# The seed of each run is written in the line learning.seed of networks_params.yaml
if ! grep -q '^ *seed:' $CASE/networks_params.yaml; then
    echo "networks_params.yaml has no line 'seed:' in learning: add 'seed: null'" >&2
    exit 1
fi

# Model of each run: MODEL_<model_name_suffix of networks_params.yaml>
MODEL=MODEL_$(sed -n 's/^model_name_suffix: *\([^ #]*\).*/\1/p' $CASE/networks_params.yaml)

# One folder per seed, all trained at the same time, each tested after its training (the runs share the tasks of the
# job: no binding of the ranks to cores, otherwise the tests of all the runs use the same cores)
for seed in $SEEDS; do
    run=$CASE/RUNS/seed_$seed
    mkdir -p $run
    cp $CASE/ann_model_learning.py $CASE/ann_model_testing.py $run/
    sed 's/^\( *seed:\) *[^ #]*/\1 '$seed'/' $CASE/networks_params.yaml > $run/networks_params.yaml
    sed 's/^models_folder: *[^ #]*/models_folder: '$MODEL'/' $CASE/nn_testing.yaml > $run/nn_testing.yaml
    for database in $CASE/FLAMELETS_DTB_*/; do
        ln -sfn ${database%/} $run/
    done

    (cd $run && python ann_model_learning.py > training.out 2>&1 \
             && mpirun -n $NB_CPUS_PER_RUN --bind-to none python ann_model_testing.py > testing.out 2>&1) &
done

# End of all the runs
wait

# Errors of the tests over the seeds
python seed_study_summary.py
