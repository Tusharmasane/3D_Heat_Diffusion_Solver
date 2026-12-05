#pragma once

#include <mpi.h>
#include <array>
#include <cstddef>
#include <vector>

struct SimulationParams {
    int global_nx = 256;
    int global_ny = 256;
    int global_nz = 256;
    double length = 1.0;       // Cubic domain [0, L]^3
    double alpha = 0.01;       // Thermal diffusivity
    double dt = 0.0001;        // Time step
    int num_steps = 500;       // Explicit iterations
};

struct Domain3D {
    MPI_Comm cart_comm = MPI_COMM_NULL;
    int rank = 0;
    int size = 1;

    std::array<int, 3> dims{0, 0, 0};
    std::array<int, 3> coords{0, 0, 0};

    // Neighbors: [0]=-x, [1]=+x, [2]=-y, [3]=+y, [4]=-z, [5]=+z
    std::array<int, 6> neighbors{
        MPI_PROC_NULL, MPI_PROC_NULL,
        MPI_PROC_NULL, MPI_PROC_NULL,
        MPI_PROC_NULL, MPI_PROC_NULL
    };

    int nx = 0, ny = 0, nz = 0;             // Local interior dimensions
    int pad_nx = 0, pad_ny = 0, pad_nz = 0; // Padded dimensions (+2 for halos)
    int offset_x = 0, offset_y = 0, offset_z = 0;

    inline size_t idx(int i, int j, int k) const noexcept {
        return (static_cast<size_t>(i) * pad_ny + j) * pad_nz + k;
    }
};

struct HaloBuffers {
    std::array<std::vector<double>, 6> send;
    std::array<std::vector<double>, 6> recv;

    explicit HaloBuffers(const Domain3D& dom);
};

// Domain & Stability Functions
double validate_stability(const SimulationParams& params, int rank);
Domain3D setup_cartesian_domain(const SimulationParams& params);

// Solver & Communication Functions
double exact_solution(double x, double y, double z, double t, double L, double alpha);
void initialize_field(const Domain3D& dom, const SimulationParams& params, std::vector<double>& u);
void apply_physical_boundaries(const Domain3D& dom, std::vector<double>& u);
void exchange_halos(const Domain3D& dom, std::vector<double>& u, HaloBuffers& buf);
void step_stencil_7pt(const Domain3D& dom, const std::vector<double>& u_curr, std::vector<double>& u_next, double r);
double compute_max_error(const Domain3D& dom, const SimulationParams& params, const std::vector<double>& u, double final_time);
