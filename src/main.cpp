#include "heat3d.hpp"
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    SimulationParams params;
    if (argc >= 2) {
        const int n = std::atoi(argv[1]);
        params.global_nx = n;
        params.global_ny = n;
        params.global_nz = n;
    }
    if (argc >= 3) {
        params.num_steps = std::atoi(argv[2]);
    }
    if (argc >= 4) {
        params.dt = std::atof(argv[3]);
    }

    const double r = validate_stability(params, world_rank);
    Domain3D dom = setup_cartesian_domain(params);

    const size_t total_cells = static_cast<size_t>(dom.pad_nx) * dom.pad_ny * dom.pad_nz;
    std::vector<double> u_curr(total_cells, 0.0);
    std::vector<double> u_next(total_cells, 0.0);
    HaloBuffers halo_buffers(dom);

    initialize_field(dom, params, u_curr);
    apply_physical_boundaries(dom, u_curr);
    u_next = u_curr;

    MPI_Barrier(dom.cart_comm);
    const double t_start = MPI_Wtime();

    for (int step = 0; step < params.num_steps; ++step) {
        exchange_halos(dom, u_curr, halo_buffers);
        step_stencil_7pt(dom, u_curr, u_next, r);
        std::swap(u_curr, u_next);
    }

    MPI_Barrier(dom.cart_comm);
    const double elapsed = MPI_Wtime() - t_start;

    const double final_time = params.num_steps * params.dt;
    const double max_error = compute_max_error(dom, params, u_curr, final_time);

    if (dom.rank == 0) {
        std::cout << "=== 3D Heat Diffusion Solver (C-DAC HPC) ===\n"
                  << "Global Grid  : " << params.global_nx << " x " << params.global_ny << " x " << params.global_nz << "\n"
                  << "MPI Topology : " << dom.size << " ranks (" << dom.dims[0] << " x " << dom.dims[1] << " x " << dom.dims[2] << ")\n"
                  << "CFL Number   : " << r << " (Max allowed: " << (1.0 / 6.0) << ")\n"
                  << "Iterations   : " << params.num_steps << " (Final t = " << final_time << ")\n"
                  << "Max L_inf Err: " << max_error << "\n"
                  << "Elapsed Time : " << elapsed << " s\n";
    }

    MPI_Comm_free(&dom.cart_comm);
    MPI_Finalize();
    return 0;
}
