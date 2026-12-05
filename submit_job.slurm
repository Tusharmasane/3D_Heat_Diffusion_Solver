#!/bin/bash
#SBATCH --job-name=heat3d_mpi
#SBATCH --partition=cpu                # Check available partition via 'sinfo' (e.g., cpu, standard, compute)
#SBATCH --nodes=2                      # Number of compute nodes
#SBATCH --ntasks-per-node=40           # MPI ranks per node (40 or 48 on typical C-DAC Xeon nodes)
#SBATCH --time=00:15:00                # Wall-clock limit (HH:MM:SS)
#SBATCH --output=heat3d_%j.out         # Standard output log (%j = Job ID)
#SBATCH --error=heat3d_%j.err          # Standard error log

# 1. Clean environment and load compiler + MPI modules
module purge
# Option A: GCC + OpenMPI (common on PARAM Rudra / Brahma / Shivay)
module load gcc openmpi
# Option B: Intel OneAPI (if preferred, comment Option A and uncomment below)
# module load intel/oneapi mpi compiler

# 2. Ensure single-threaded execution per MPI rank (pure MPI)
export OMP_NUM_THREADS=1

# 3. Compile fresh binary on the allocated compute environment
make clean && make

# 4. Run solver across all allocated MPI tasks (2 nodes * 40 ranks = 80 ranks)
# Arguments: <grid_size> <num_steps> <dt>
mpirun -np $SLURM_NTASKS ./heat3d_mpi 256 500 0.0001
