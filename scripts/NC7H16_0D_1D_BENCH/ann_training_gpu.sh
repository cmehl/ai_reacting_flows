#!/bin/bash
# Training of the networks (ann_model_learning.py) on one GPU of orion: sbatch Carte_Job_training_gpu.sh from the case folder
#SBATCH -J PYTHON_NC7H16_bench_training         # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 1                         # Number of tasks
#SBATCH -p gpgpu                     # GPU partition (4 GPUs per node)
#SBATCH --gres=gpu:1                 # Number of GPUs
#SBATCH -t 0-10:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH --wckey vkm03001             # Project ID

set -x

# GPU seen by the job (training uses cuda:0 if available, else CPU)
nvidia-smi

python ann_model_learning.py
