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

// ---------------------------------------------------------------------------
// Fused kernels: one thread per cell computes the per-cell sum of squares and then
// updates all q orientations, so the field is read once per step instead of twice
// and no sum_squares buffer is needed. Launched with a 2-D block over (x, y) and
// gridDim.z = nz.
//
// SoA = false: cell-major layout, index cell*q + orientation (same as the host).
//   Neighboring threads read addresses q floats apart, so loads are strided.
// SoA = true:  orientation-major layout, index orientation*cells + cell.
//   Neighboring threads read neighboring addresses, so loads are coalesced.
// ---------------------------------------------------------------------------
template <bool SoA>
__device__ inline std::size_t value_index(std::size_t cell, int orientation,
                                          std::size_t cells, int q) {
    return SoA ? static_cast<std::size_t>(orientation) * cells + cell
               : cell * static_cast<std::size_t>(q) + orientation;
}

template <bool SoA>
__global__ void evolve_fused(const float *eta, float *next, DeviceGrid grid,
                             ModelParameters model) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;
    if (x >= grid.nx || y >= grid.ny)
        return;

    const std::size_t cells =
        static_cast<std::size_t>(grid.nx) * grid.ny * static_cast<std::size_t>(grid.nz);
    const int q = grid.q;
    const std::size_t cell = cell_index(grid, x, y, z);
    const std::size_t cxm = cell_index(grid, x == 0 ? grid.nx - 1 : x - 1, y, z);
    const std::size_t cxp = cell_index(grid, x == grid.nx - 1 ? 0 : x + 1, y, z);
    const std::size_t cym = cell_index(grid, x, y == 0 ? grid.ny - 1 : y - 1, z);
    const std::size_t cyp = cell_index(grid, x, y == grid.ny - 1 ? 0 : y + 1, z);
    const std::size_t czm = cell_index(grid, x, y, z == 0 ? grid.nz - 1 : z - 1);
    const std::size_t czp = cell_index(grid, x, y, z == grid.nz - 1 ? 0 : z + 1);

    float sum = 0.0f;
    for (int orientation = 0; orientation < q; ++orientation) {
        const float value = eta[value_index<SoA>(cell, orientation, cells, q)];
        sum += value * value;
    }

    for (int orientation = 0; orientation < q; ++orientation) {
        const std::size_t index = value_index<SoA>(cell, orientation, cells, q);
        const float value = eta[index];
        // Same term order as the CPU reference so results stay comparable.
        float laplacian = 0.0f;
        if (grid.nx > 1)
            laplacian += eta[value_index<SoA>(cxm, orientation, cells, q)] +
                         eta[value_index<SoA>(cxp, orientation, cells, q)] - 2.0f * value;
        if (grid.ny > 1)
            laplacian += eta[value_index<SoA>(cym, orientation, cells, q)] +
                         eta[value_index<SoA>(cyp, orientation, cells, q)] - 2.0f * value;
        if (grid.nz > 1)
            laplacian += eta[value_index<SoA>(czm, orientation, cells, q)] +
                         eta[value_index<SoA>(czp, orientation, cells, q)] - 2.0f * value;
        laplacian *= model.inverse_dx2;
        next[index] = explicit_euler_update(model, value, sum - value * value, laplacian);
    }
}

__device__ inline int wrap(int i, int n) { return ((i % n) + n) % n; }

// Fused SoA kernel with shared-memory tiling. For each orientation the block stages
// its (blockDim.x + 2) x (blockDim.y + 2) slice of the current z-plane, including a
// one-cell periodic halo, in shared memory, so each x/y neighbor value is read from
// global memory once per block instead of up to five times. The z neighbors are
// read directly from global memory (those loads are already coalesced).
// Dynamic shared memory: (blockDim.x + 2) * (blockDim.y + 2) floats.
__global__ void evolve_tiled_soa(const float *eta, float *next, DeviceGrid grid,
                                 ModelParameters model) {
    extern __shared__ float tile[];
    const int x0 = blockIdx.x * blockDim.x;
    const int y0 = blockIdx.y * blockDim.y;
    const int x = x0 + threadIdx.x;
    const int y = y0 + threadIdx.y;
    const int z = blockIdx.z;
    // Out-of-range threads still help load the tile and reach every barrier.
    const bool active = x < grid.nx && y < grid.ny;

    const int pitch = blockDim.x + 2;
    const int tile_size = pitch * (blockDim.y + 2);
    const int thread = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_threads = blockDim.x * blockDim.y;
    const std::size_t cells =
        static_cast<std::size_t>(grid.nx) * grid.ny * static_cast<std::size_t>(grid.nz);
    const std::size_t plane = static_cast<std::size_t>(z) * grid.nx * grid.ny;

    std::size_t cell = 0;
    std::size_t czm = 0;
    std::size_t czp = 0;
    float sum = 0.0f;
    if (active) {
        cell = cell_index(grid, x, y, z);
        czm = cell_index(grid, x, y, z == 0 ? grid.nz - 1 : z - 1);
        czp = cell_index(grid, x, y, z == grid.nz - 1 ? 0 : z + 1);
        for (int orientation = 0; orientation < grid.q; ++orientation) {
            const float value = eta[static_cast<std::size_t>(orientation) * cells + cell];
            sum += value * value;
        }
    }

    const int t = (threadIdx.y + 1) * pitch + threadIdx.x + 1; // this cell in the tile
    for (int orientation = 0; orientation < grid.q; ++orientation) {
        const float *field = eta + static_cast<std::size_t>(orientation) * cells;
        __syncthreads(); // the previous orientation's tile is no longer being read
        for (int i = thread; i < tile_size; i += block_threads) {
            const int gx = wrap(x0 + i % pitch - 1, grid.nx);
            const int gy = wrap(y0 + i / pitch - 1, grid.ny);
            tile[i] = field[plane + static_cast<std::size_t>(gy) * grid.nx + gx];
        }
        __syncthreads();
        if (!active)
            continue;

        const float value = tile[t];
        float laplacian = 0.0f;
        if (grid.nx > 1)
            laplacian += tile[t - 1] + tile[t + 1] - 2.0f * value;
        if (grid.ny > 1)
            laplacian += tile[t - pitch] + tile[t + pitch] - 2.0f * value;
        if (grid.nz > 1)
            laplacian += field[czm] + field[czp] - 2.0f * value;
        laplacian *= model.inverse_dx2;
        next[static_cast<std::size_t>(orientation) * cells + cell] =
            explicit_euler_update(model, value, sum - value * value, laplacian);
    }
}

} // namespace phasefield::cuda_detail
