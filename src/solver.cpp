#include "heat3d.hpp"
#include <algorithm>
#include <cmath>

double exact_solution(double x, double y, double z, double t, double L, double alpha) {
    constexpr double pi = 3.14159265358979323846;
    const double k = pi / L;
    const double decay = std::exp(-3.0 * alpha * k * k * t);
    return std::sin(k * x) * std::sin(k * y) * std::sin(k * z) * decay;
}

void initialize_field(const Domain3D& dom, const SimulationParams& params, std::vector<double>& u) {
    const double dx = params.length / static_cast<double>(params.global_nx - 1);
    std::fill(u.begin(), u.end(), 0.0);

    for (int i = 1; i <= dom.nx; ++i) {
        const double x = (dom.offset_x + (i - 1)) * dx;
        for (int j = 1; j <= dom.ny; ++j) {
            const double y = (dom.offset_y + (j - 1)) * dx;
            for (int k = 1; k <= dom.nz; ++k) {
                const double z = (dom.offset_z + (k - 1)) * dx;
                u[dom.idx(i, j, k)] = exact_solution(x, y, z, 0.0, params.length, params.alpha);
            }
        }
    }
}

void apply_physical_boundaries(const Domain3D& dom, std::vector<double>& u) {
    if (dom.neighbors[0] == MPI_PROC_NULL)
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(1, j, k)] = 0.0;

    if (dom.neighbors[1] == MPI_PROC_NULL)
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(dom.nx, j, k)] = 0.0;

    if (dom.neighbors[2] == MPI_PROC_NULL)
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(i, 1, k)] = 0.0;

    if (dom.neighbors[3] == MPI_PROC_NULL)
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(i, dom.ny, k)] = 0.0;

    if (dom.neighbors[4] == MPI_PROC_NULL)
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                u[dom.idx(i, j, 1)] = 0.0;

    if (dom.neighbors[5] == MPI_PROC_NULL)
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                u[dom.idx(i, j, dom.nz)] = 0.0;
}

namespace {

void pack_halos(const Domain3D& dom, const std::vector<double>& u, HaloBuffers& buf) {
    if (dom.neighbors[0] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                buf.send[0][p++] = u[dom.idx(1, j, k)];
    }
    if (dom.neighbors[1] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                buf.send[1][p++] = u[dom.idx(dom.nx, j, k)];
    }
    if (dom.neighbors[2] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                buf.send[2][p++] = u[dom.idx(i, 1, k)];
    }
    if (dom.neighbors[3] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                buf.send[3][p++] = u[dom.idx(i, dom.ny, k)];
    }
    if (dom.neighbors[4] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                buf.send[4][p++] = u[dom.idx(i, j, 1)];
    }
    if (dom.neighbors[5] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                buf.send[5][p++] = u[dom.idx(i, j, dom.nz)];
    }
}

void unpack_halos(const Domain3D& dom, std::vector<double>& u, const HaloBuffers& buf) {
    if (dom.neighbors[0] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(0, j, k)] = buf.recv[0][p++];
    }
    if (dom.neighbors[1] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int j = 1; j <= dom.ny; ++j)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(dom.nx + 1, j, k)] = buf.recv[1][p++];
    }
    if (dom.neighbors[2] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(i, 0, k)] = buf.recv[2][p++];
    }
    if (dom.neighbors[3] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int k = 1; k <= dom.nz; ++k)
                u[dom.idx(i, dom.ny + 1, k)] = buf.recv[3][p++];
    }
    if (dom.neighbors[4] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                u[dom.idx(i, j, 0)] = buf.recv[4][p++];
    }
    if (dom.neighbors[5] != MPI_PROC_NULL) {
        size_t p = 0;
        for (int i = 1; i <= dom.nx; ++i)
            for (int j = 1; j <= dom.ny; ++j)
                u[dom.idx(i, j, dom.nz + 1)] = buf.recv[5][p++];
    }
}

} // namespace

void exchange_halos(const Domain3D& dom, std::vector<double>& u, HaloBuffers& buf) {
    pack_halos(dom, u, buf);

    std::array<MPI_Request, 12> requests;
    requests.fill(MPI_REQUEST_NULL);

    constexpr std::array<int, 6> opposite_dir{1, 0, 3, 2, 5, 4};

    for (int dir = 0; dir < 6; ++dir) {
        const int count = static_cast<int>(buf.send[dir].size());
        MPI_Irecv(buf.recv[dir].data(), count, MPI_DOUBLE,
                  dom.neighbors[dir], opposite_dir[dir], dom.cart_comm, &requests[dir]);

        MPI_Isend(buf.send[dir].data(), count, MPI_DOUBLE,
                  dom.neighbors[dir], dir, dom.cart_comm, &requests[6 + dir]);
    }

    MPI_Waitall(12, requests.data(), MPI_STATUSES_IGNORE);
    unpack_halos(dom, u, buf);
}

void step_stencil_7pt(const Domain3D& dom,
                      const std::vector<double>& u_curr,
                      std::vector<double>& u_next,
                      double r) {
    const int i_start = (dom.neighbors[0] == MPI_PROC_NULL) ? 2 : 1;
    const int i_end   = (dom.neighbors[1] == MPI_PROC_NULL) ? dom.nx - 1 : dom.nx;
    const int j_start = (dom.neighbors[2] == MPI_PROC_NULL) ? 2 : 1;
    const int j_end   = (dom.neighbors[3] == MPI_PROC_NULL) ? dom.ny - 1 : dom.ny;
    const int k_start = (dom.neighbors[4] == MPI_PROC_NULL) ? 2 : 1;
    const int k_end   = (dom.neighbors[5] == MPI_PROC_NULL) ? dom.nz - 1 : dom.nz;

    const double center_weight = 1.0 - 6.0 * r;

    for (int i = i_start; i <= i_end; ++i) {
        for (int j = j_start; j <= j_end; ++j) {
            for (int k = k_start; k <= k_end; ++k) {
                const size_t c = dom.idx(i, j, k);
                const double laplacian_sum =
                    u_curr[dom.idx(i - 1, j, k)] + u_curr[dom.idx(i + 1, j, k)] +
                    u_curr[dom.idx(i, j - 1, k)] + u_curr[dom.idx(i, j + 1, k)] +
                    u_curr[dom.idx(i, j, k - 1)] + u_curr[dom.idx(i, j, k + 1)];

                u_next[c] = center_weight * u_curr[c] + r * laplacian_sum;
            }
        }
    }
}

double compute_max_error(const Domain3D& dom,
                         const SimulationParams& params,
                         const std::vector<double>& u,
                         double final_time) {
    const double dx = params.length / static_cast<double>(params.global_nx - 1);
    double local_max_err = 0.0;

    for (int i = 1; i <= dom.nx; ++i) {
        const double x = (dom.offset_x + (i - 1)) * dx;
        for (int j = 1; j <= dom.ny; ++j) {
            const double y = (dom.offset_y + (j - 1)) * dx;
            for (int k = 1; k <= dom.nz; ++k) {
                const double z = (dom.offset_z + (k - 1)) * dx;
                const double ref = exact_solution(x, y, z, final_time, params.length, params.alpha);
                const double err = std::abs(u[dom.idx(i, j, k)] - ref);
                local_max_err = std::max(local_max_err, err);
            }
        }
    }

    double global_max_err = 0.0;
    MPI_Allreduce(&local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_MAX, dom.cart_comm);
    return global_max_err;
}
