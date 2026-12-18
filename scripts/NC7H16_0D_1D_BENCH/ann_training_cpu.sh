#!/bin/bash
# Training of the networks (ann_model_learning.py) on CPU, one process with several threads:
# sbatch ann_training_cpu.sh from the case folder, in the Python environment of the repository.
#SBATCH -J PYTHON_NC7H16_bench_training_cpu   # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 1                         # Number of tasks (one training)
#SBATCH --cpus-per-task 16           # Threads of PyTorch
#SBATCH -t 0-10:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH -q normal                    # Class Job
#SBATCH --wckey vkm03001             # Project ID

set -x
ulimit -s unlimited

# Threads of PyTorch: the CPUs of the task (no GPU on the node: training on CPU)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python ann_model_learning.py
