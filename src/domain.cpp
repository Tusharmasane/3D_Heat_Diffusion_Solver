#include "heat3d.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

HaloBuffers::HaloBuffers(const Domain3D& dom) {
    const size_t yz_size = static_cast<size_t>(dom.ny) * dom.nz;
    const size_t xz_size = static_cast<size_t>(dom.nx) * dom.nz;
    const size_t xy_size = static_cast<size_t>(dom.nx) * dom.ny;

    send[0].resize(yz_size); recv[0].resize(yz_size); // -x
    send[1].resize(yz_size); recv[1].resize(yz_size); // +x
    send[2].resize(xz_size); recv[2].resize(xz_size); // -y
    send[3].resize(xz_size); recv[3].resize(xz_size); // +y
    send[4].resize(xy_size); recv[4].resize(xy_size); // -z
    send[5].resize(xy_size); recv[5].resize(xy_size); // +z
}

double validate_stability(const SimulationParams& params, int rank) {
    const double dx = params.length / static_cast<double>(params.global_nx - 1);
    const double dy = params.length / static_cast<double>(params.global_ny - 1);
    const double dz = params.length / static_cast<double>(params.global_nz - 1);

    if (std::abs(dx - dy) > 1e-12 || std::abs(dx - dz) > 1e-12) {
        if (rank == 0) {
            std::cerr << "Error: Uniform grid spacing (dx == dy == dz) required.\n";
        }
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    const double r = params.alpha * params.dt / (dx * dx);
    constexpr double r_max = 1.0 / 6.0;

    if (r > r_max) {
        if (rank == 0) {
            std::cerr << "Stability violation: r = " << r << " > 1/6 (" << r_max << ").\n";
        }
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    return r;
}

Domain3D setup_cartesian_domain(const SimulationParams& params) {
    Domain3D dom;
    MPI_Comm_size(MPI_COMM_WORLD, &dom.size);

    MPI_Dims_create(dom.size, 3, dom.dims.data());

    std::array<int, 3> periods{0, 0, 0};
    constexpr int reorder = 1;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dom.dims.data(), periods.data(), reorder, &dom.cart_comm);

    MPI_Comm_rank(dom.cart_comm, &dom.rank);
    MPI_Cart_coords(dom.cart_comm, dom.rank, 3, dom.coords.data());

    MPI_Cart_shift(dom.cart_comm, 0, 1, &dom.neighbors[0], &dom.neighbors[1]);
    MPI_Cart_shift(dom.cart_comm, 1, 1, &dom.neighbors[2], &dom.neighbors[3]);
    MPI_Cart_shift(dom.cart_comm, 2, 1, &dom.neighbors[4], &dom.neighbors[5]);

    auto decompose_1d = [](int global_n, int num_procs, int coord, int& local_n, int& offset) {
        const int base = global_n / num_procs;
        const int rem = global_n % num_procs;
        local_n = base + (coord < rem ? 1 : 0);
        offset = coord * base + std::min(coord, rem);
    };

    decompose_1d(params.global_nx, dom.dims[0], dom.coords[0], dom.nx, dom.offset_x);
    decompose_1d(params.global_ny, dom.dims[1], dom.coords[1], dom.ny, dom.offset_y);
    decompose_1d(params.global_nz, dom.dims[2], dom.coords[2], dom.nz, dom.offset_z);

    dom.pad_nx = dom.nx + 2;
    dom.pad_ny = dom.ny + 2;
    dom.pad_nz = dom.nz + 2;

    return dom;
}
