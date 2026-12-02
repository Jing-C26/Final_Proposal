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

template <typename Index>
__global__ void evolve_step(const float *eta, float *next, const float *sum_squares,
                            Index values, DeviceGrid grid, ModelParameters model) {
    const Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= values)
        return;

    const Index cell = index / grid.q;
    const Index row = cell / grid.nx;
    const int x = static_cast<int>(cell % grid.nx);
    const int y = static_cast<int>(row % grid.ny);
    const int z = static_cast<int>(row / grid.ny);
    const Index sx = grid.q;
    const Index sy = sx * grid.nx;
    const Index sz = sy * grid.ny;

    const float value = eta[index];
    float laplacian = 0.0f;
    if (grid.nx > 1) {
        const Index wrap = sx * (grid.nx - 1);
        laplacian += eta[x == 0 ? index + wrap : index - sx] +
                     eta[x == grid.nx - 1 ? index - wrap : index + sx] - 2.0f * value;
    }
    if (grid.ny > 1) {
        const Index wrap = sy * (grid.ny - 1);
        laplacian += eta[y == 0 ? index + wrap : index - sy] +
                     eta[y == grid.ny - 1 ? index - wrap : index + sy] - 2.0f * value;
    }
    if (grid.nz > 1) {
        const Index wrap = sz * (grid.nz - 1);
        laplacian += eta[z == 0 ? index + wrap : index - sz] +
                     eta[z == grid.nz - 1 ? index - wrap : index + sz] - 2.0f * value;
    }
    laplacian *= model.inverse_dx2;

    const float other_squares = sum_squares[cell] - value * value;
    next[index] = explicit_euler_update(model, value, other_squares, laplacian);
}

} // namespace phasefield::cuda_detail
