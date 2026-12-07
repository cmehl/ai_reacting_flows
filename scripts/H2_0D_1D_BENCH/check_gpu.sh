#!/bin/bash
# Check of PyTorch on one GPU of orion (CUDA version of the PyTorch build versus the driver, first allocations):
# sbatch check_gpu.sh from the case folder, in the Python environment of the repository. Output in check_gpu.o<job id>.
#SBATCH -J PYTHON_check_gpu                 # Job name
#SBATCH -N 1                         # Number of nodes
#SBATCH -n 1                         # Number of tasks
#SBATCH -p gpgpu                     # GPU partition
#SBATCH --gres=gpu:1                 # Number of GPUs
#SBATCH -t 0-00:05:00                # Elapsed time limit (days-hours:minutes:seconds)
#SBATCH -o check_gpu.o%j             # Standard output. %j is the job id
#SBATCH -e check_gpu.e%j             # Error output. %j is the job id
#SBATCH --wckey vkm03001             # Project ID

set -x

# Driver and GPU of the job (CUDA Version: highest CUDA supported by the driver)
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# Limits of the job: CUDA reserves a virtual address range larger than the GPU memory at its start, which fails
# (reported as "out of memory") under a virtual memory limit (ulimit -v) of a few GB
ulimit -a
cat /sys/fs/cgroup/memory.max 2>/dev/null
echo "SLURM_MEM_PER_CPU=$SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE=$SLURM_MEM_PER_NODE"

# Virtual memory limit lifted (up to the hard limit)
ulimit -v unlimited
ulimit -v

python - <<'EOF'
import torch

# PyTorch build and CUDA runtime
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available(), "- devices:", torch.cuda.device_count())
print("device 0:", torch.cuda.get_device_name(0))

# First allocations on the GPU: a tensor, then a small network as in NN_manager
x = torch.zeros(1, device="cuda")
print("tensor on GPU: OK", x)

model = torch.nn.Linear(10, 10).to("cuda").to(torch.float64)
y = model(torch.ones(4, 10, dtype=torch.float64, device="cuda"))
print("network on GPU: OK", y.shape)
print("memory allocated [MB]:", torch.cuda.memory_allocated() / 1e6)
EOF
