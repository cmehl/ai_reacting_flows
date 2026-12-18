#!/bin/bash
# Tests of the trained runs of a seed study again, without training (e.g. tests killed in ann_training_multi_gpu.sh):
# sbatch seed_study_testing.sh [runs folder, default RUNS] from the case folder, in the Python environment of the
# repository and with the MPI modules loaded.
# Each run <runs folder>/seed_<s>/ is tested with its own nn_testing.yaml on all the tasks of the job, one run after
# the other: its TESTING_<model>/ and testing.out are overwritten. Then <runs folder>/seed_study_summary.yaml.
# The databases of the case (FLAMELETS_DTB_*) are linked again in each run, for the test cases of nn_testing.yaml.
#SBATCH -J PYTHON_NC7H16_bench_seed_tests  # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH --ntasks-per-node 32         # MPI ranks of the tests
#SBATCH -t 0-02:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH -q normal                    # Class Job
#SBATCH --wckey vkm03001             # Project ID

set -x

RUNS_FOLDER=${1:-RUNS}

CASE=$SLURM_SUBMIT_DIR
for run in $CASE/$RUNS_FOLDER/seed_*/; do
    for database in $CASE/FLAMELETS_DTB_*/; do
        ln -sfn ${database%/} $run
    done
    (cd $run && mpirun -n $SLURM_NTASKS python ann_model_testing.py > testing.out 2>&1)
done

# Errors of the tests over the seeds
python seed_study_summary.py $RUNS_FOLDER
