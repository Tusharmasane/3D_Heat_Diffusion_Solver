# 🔥 3D Heat Diffusion Solver (`heat3d_mpi`)

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![MPI](https://img.shields.io/badge/MPI-OpenMPI-0F172A?style=flat-square)
![Slurm](https://img.shields.io/badge/Scheduler-Slurm-334155?style=flat-square)

A parallel solver for the 3D transient heat equation, using an explicit finite-difference stencil and MPI. It splits a uniform grid over a 3D Cartesian process topology and overlaps halo exchange with interior computation. It is designed to run on multi-node HPC clusters and on a single workstation.

## 📖 Contents

- [Features](#-features)
- [Numerical Method](#-numerical-method)
- [Parallel Design](#-parallel-design)
- [Build](#-build)
- [Run](#-run)
- [Slurm Submission](#-slurm-submission)
- [Verification](#-verification)
- [Author](#-author)

## ✨ Features

- 7-point explicit stencil with forward Euler time stepping
- 3D domain decomposition with `MPI_Dims_create` and `MPI_Cart_create`
- Non-blocking six-face halo exchange (`MPI_Isend` / `MPI_Irecv`)
- Stability check before time integration starts
- Maximum error against the analytical solution, reduced across all ranks

## 🧮 Numerical Method

### Governing equation

Isotropic thermal diffusion on the domain Ω = [0, L]³:

```math
\frac{\partial u}{\partial t} = \alpha \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2} \right)
```

Here `u(x, y, z, t)` is temperature and `α` is thermal diffusivity.

### Discretization

Second-order central differences in space (Δx = Δy = Δz = h) and first-order forward Euler in time:

```math
u_{i,j,k}^{n+1} = u_{i,j,k}^{n} + r \left( u_{i+1,j,k}^{n} + u_{i-1,j,k}^{n} + u_{i,j+1,k}^{n} + u_{i,j-1,k}^{n} + u_{i,j,k+1}^{n} + u_{i,j,k-1}^{n} - 6u_{i,j,k}^{n} \right)
```

```math
r = \frac{\alpha \, \Delta t}{h^2}
```

### Stability

Von Neumann analysis requires `r ≤ 1/6 ≈ 0.166667`. The solver checks this at start-up. The reference configuration uses `r = 0.065025`.

## 🧩 Parallel Design

| Aspect | Implementation |
|---|---|
| Global grid | 256 × 256 × 256 (16,777,216 points) |
| Topology | `Px × Py × Pz`, factored automatically |
| Halo | 1-cell ghost layer: `[nx+2][ny+2][nz+2]` |
| Boundaries | Dirichlet `u = 0`; `MPI_PROC_NULL` neighbours via `MPI_Cart_shift` |
| Memory | About 128 MiB per double-precision global grid array, excluding halos |

Each time step:

```mermaid
flowchart LR
    A[Pack six faces] --> B[Post Isend / Irecv]
    B --> C[Update interior cells]
    C --> D[MPI_Waitall]
    D --> E[Unpack ghost layers]
    E --> F[Update boundary-adjacent cells]
```

At the final time (`t = 0.05`), the L∞ error is collected with `MPI_Reduce` and `MPI_MAX`.

## 🔨 Build

**Requirements:** a C++17 compiler and an MPI implementation such as OpenMPI.

**Linux cluster (x86_64):**

```bash
mpicxx -O3 -std=c++17 -march=native src/*.cpp -o heat3d_mpi
```

**macOS (Apple Silicon):**

```bash
mpicxx -O3 -std=c++17 -mcpu=native src/*.cpp -o heat3d_mpi
```

> `native` optimizes for the machine you compile on. On a cluster, make sure the build machine and compute nodes have compatible CPUs.

## ▶️ Run

```bash
# single rank
mpirun -np 1 ./heat3d_mpi

# eight ranks (needs at least 8 available slots)
mpirun -np 8 ./heat3d_mpi
```

## 🖧 Slurm Submission

Target setup: cluster `hpccluster`, 2 compute nodes, 8 MPI ranks, with the shared NFS volume `/hpc_share`.

`submit_heat3d.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=heat3d_mpi
#SBATCH --partition=compute
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --mem-per-cpu=500M
#SBATCH --time=00:30:00
#SBATCH --output=/hpc_share/results/heat3d_%j.out
#SBATCH --error=/hpc_share/results/heat3d_%j.err

echo "Job ID         : $SLURM_JOB_ID"
echo "Allocated Nodes: $SLURM_JOB_NODELIST"
echo "Total MPI Ranks: $SLURM_NTASKS"
echo "Start Time     : $(date)"
echo "------------------------------------------------------------"

mpirun /hpc_share/heat3d_mpi/heat3d_mpi

echo "------------------------------------------------------------"
echo "End Time       : $(date)"
```

Submit from the head node (`node1`). Create the results directory first, because Slurm opens the log files before the script runs:

```bash
mkdir -p /hpc_share/results
sbatch /hpc_share/heat3d_mpi/submit_heat3d.sh
```

## ✅ Verification

Single-rank baseline run on a MacBook Air:

```text
=== 3D Heat Diffusion Solver
Global Grid  : 256 x 256 x 256
MPI Topology : 1 ranks (1 x 1 x 1)
CFL Number   : 0.065025 (Max allowed: 0.166667)
Iterations   : 500 (Final t = 0.05)
Max L_inf Err: 3.14462e-08
Elapsed Time : 4.04728 s
```

| Metric | Value |
|---|---|
| Time steps | 500 |
| Final simulation time | 0.05 |
| Max L∞ error | 3.14462e-08 |
| Wall-clock time (1 rank) | 4.04728 s |

The small error shows close agreement with the analytical solution at this resolution. Measuring the order of convergence would need runs at several grid sizes.

Multi-node timings are not reported here.

## 👤 Author

**Tushar Masane** · [GitHub](https://github.com/Tusharmasane) · [LinkedIn](https://www.linkedin.com/in/tushar-masane)
