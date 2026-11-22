#pragma once

#include "phasefield/model.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace phasefield::cuda_detail {

struct DeviceGrid {
    int nx;
    int ny;
    int nz;
    int q;
};

__device__ inline std::size_t cell_index(const DeviceGrid &grid, int x, int y, int z) {
    return (static_cast<std::size_t>(z) * grid.ny + y) * grid.nx + x;
}

__global__ void compute_sum_squares(const float *eta, float *sum_squares,
                                    std::size_t cells, int q) {
    const std::size_t cell =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= cells)
        return;
    float sum = 0.0f;
    for (int orientation = 0; orientation < q; ++orientation) {
        const float value = eta[cell * static_cast<std::size_t>(q) + orientation];
        sum += value * value;
    }
    sum_squares[cell] = sum;
}

__global__ void evolve_step(const float *eta, float *next, const float *sum_squares,
                            std::size_t values, DeviceGrid grid, ModelParameters model) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= values)
        return;

    const int orientation = static_cast<int>(index % grid.q);
    const std::size_t cell = index / grid.q;
    const int x = static_cast<int>(cell % grid.nx);
    const int y = static_cast<int>((cell / grid.nx) % grid.ny);
    const int z =
        static_cast<int>(cell / (static_cast<std::size_t>(grid.nx) * grid.ny));
    const int xm = grid.nx == 1 ? x : (x + grid.nx - 1) % grid.nx;
    const int xp = grid.nx == 1 ? x : (x + 1) % grid.nx;
    const int ym = grid.ny == 1 ? y : (y + grid.ny - 1) % grid.ny;
    const int yp = grid.ny == 1 ? y : (y + 1) % grid.ny;
    const int zm = grid.nz == 1 ? z : (z + grid.nz - 1) % grid.nz;
    const int zp = grid.nz == 1 ? z : (z + 1) % grid.nz;

    const float value = eta[index];
    float laplacian = 0.0f;
    if (grid.nx > 1)
        laplacian += eta[cell_index(grid, xm, y, z) * grid.q + orientation] +
                     eta[cell_index(grid, xp, y, z) * grid.q + orientation] -
                     2.0f * value;
    if (grid.ny > 1)
        laplacian += eta[cell_index(grid, x, ym, z) * grid.q + orientation] +
                     eta[cell_index(grid, x, yp, z) * grid.q + orientation] -
                     2.0f * value;
    if (grid.nz > 1)
        laplacian += eta[cell_index(grid, x, y, zm) * grid.q + orientation] +
                     eta[cell_index(grid, x, y, zp) * grid.q + orientation] -
                     2.0f * value;
    laplacian *= model.inverse_dx2;

    const float other_squares = sum_squares[cell] - value * value;
    next[index] = explicit_euler_update(model, value, other_squares, laplacian);
}

} // namespace phasefield::cuda_detail
