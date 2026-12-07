#!/bin/bash
# Several independent trainings (e.g. a seed study) at once, one per GPU of one node of orion:
# sbatch ann_training_multi_gpu.sh from the case folder, in the Python environment of the repository.
# Run i is trained in RUNS/run_<i>/, with a copy of networks_params.yaml and a link to the database of the case:
# its model is in RUNS/run_<i>/MODELS/, its output in RUNS/run_<i>/training.out and nn_training_<timestamp>.log.
# RUNS/run_<i>/ is overwritten if it exists (new_model_folder: true).
#SBATCH -J PYTHON_H2_bench_multi_training   # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 1                         # Number of tasks
#SBATCH -p gpgpu                     # GPU partition (4 GPUs per node)
#SBATCH --gres=gpu:4                 # Number of GPUs
#SBATCH -t 0-10:00:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o job.o%j                   # Standard output. %j is the job id
#SBATCH -e job.e%j                   # Error output. %j is the job id
#SBATCH --wckey vkm03001             # Project ID

set -x

NB_GPUS=4                            # GPUs of the job (--gres above)
NB_RUNS=4                            # Trainings, run i on GPU (i-1) % NB_GPUS (more runs than GPUs: several per GPU)
DATABASE=FLAMELETS_DTB_H2_0D_1D_BENCH

# CPU threads of each training (the node is shared by the runs)
export OMP_NUM_THREADS=4

# GPUs seen by the job
nvidia-smi

# One folder per run, all trained at the same time
CASE=$SLURM_SUBMIT_DIR
for i in $(seq 1 $NB_RUNS); do
    run=$CASE/RUNS/run_$i
    mkdir -p $run
    cp $CASE/ann_model_learning.py $CASE/networks_params.yaml $run/
    ln -sfn $CASE/$DATABASE $run/$DATABASE

    (cd $run && CUDA_VISIBLE_DEVICES=$(( (i - 1) % NB_GPUS )) python ann_model_learning.py > training.out 2>&1) &
done

# End of all the runs
wait
