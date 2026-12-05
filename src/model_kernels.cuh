#pragma once

#include "phasefield/model.hpp"

#include "storage.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace phasefield::cuda_detail {

// Kernels are templated on the storage type T (see storage.cuh): every value is
// widened to float with load() and every result is stored with from_float<T>().

struct DeviceGrid {
    int nx;
    int ny;
    int nz;
    int q;
};

template <bool SoA, typename T>
__global__ void compute_sum_squares(const T *eta, float *sum_squares,
                                    std::size_t cells, int q) {
    const std::size_t cell =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= cells)
        return;
    float sum = 0.0f;
    for (int orientation = 0; orientation < q; ++orientation) {
        const float value =
            load(SoA ? eta[orientation * cells + cell] : eta[cell * q + orientation]);
        sum += value * value;
    }
    sum_squares[cell] = sum;
}

template <bool SoA, typename T, typename Index>
__device__ float evolve_value(const T *eta, Index index, Index cell, float value,
                             float sum_squares, DeviceGrid grid, ModelParameters model) {
    const Index row = cell / grid.nx;
    const int x = static_cast<int>(cell % grid.nx);
    const int y = static_cast<int>(row % grid.ny);
    const int z = static_cast<int>(row / grid.ny);
    const Index sx = SoA ? 1 : grid.q;
    const Index sy = sx * grid.nx;
    const Index sz = sy * grid.ny;

    float laplacian = 0.0f;
    if (grid.nx > 1) {
        const Index wrap = sx * (grid.nx - 1);
        laplacian += load(eta[x == 0 ? index + wrap : index - sx]) +
                     load(eta[x == grid.nx - 1 ? index - wrap : index + sx]) - 2.0f * value;
    }
    if (grid.ny > 1) {
        const Index wrap = sy * (grid.ny - 1);
        laplacian += load(eta[y == 0 ? index + wrap : index - sy]) +
                     load(eta[y == grid.ny - 1 ? index - wrap : index + sy]) - 2.0f * value;
    }
    if (grid.nz > 1) {
        const Index wrap = sz * (grid.nz - 1);
        laplacian += load(eta[z == 0 ? index + wrap : index - sz]) +
                     load(eta[z == grid.nz - 1 ? index - wrap : index + sz]) - 2.0f * value;
    }
    laplacian *= model.inverse_dx2;

    const float other_squares = sum_squares - value * value;
    return explicit_euler_update(model, value, other_squares, laplacian);
}

template <bool SoA, typename T, typename Index>
__global__ void evolve_step(const T *eta, T *next, const float *sum_squares,
                            Index values, Index cells, DeviceGrid grid, ModelParameters model) {
    const Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < values) {
        const Index cell = SoA ? index % cells : index / grid.q;
        next[index] = from_float<T>(
            evolve_value<SoA>(eta, index, cell, load(eta[index]), sum_squares[cell], grid, model));
    }
}

// A block covers whole cells, so the per-cell sum can stay in shared memory.
// The first thread of each cell accumulates orientations in their original
// order to preserve the floating-point update used by the two-kernel path.
template <bool SoA, typename T, typename Index>
__global__ void evolve_with_local_sums(const T *eta, T *next, Index cells,
                                      DeviceGrid grid, ModelParameters model) {
    const unsigned int local_cell = threadIdx.y;
    const unsigned int orientation = threadIdx.x;
    const unsigned int cell_start = local_cell * blockDim.x;
    const Index cell = static_cast<Index>(blockIdx.x) * blockDim.y + local_cell;
    const bool active = cell < cells;
    const Index index = SoA ? orientation * cells + cell : cell * blockDim.x + orientation;
    extern __shared__ float amplitudes[];
    float *const sums = amplitudes + blockDim.x * blockDim.y;
    const float value = active ? load(eta[index]) : 0.0f;
    amplitudes[cell_start + orientation] = value;
    __syncthreads();
    if (active && orientation == 0) {
        float sum = 0.0f;
        for (unsigned int channel = 0; channel < blockDim.x; ++channel) {
            const float amplitude = amplitudes[cell_start + channel];
            sum += amplitude * amplitude;
        }
        sums[local_cell] = sum;
    }
    __syncthreads();
    if (active)
        next[index] = from_float<T>(
            evolve_value<SoA>(eta, index, cell, value, sums[local_cell], grid, model));
}

// ---------------------------------------------------------------------------
// One thread per cell computes the sum of squares and updates all q orientations.
// This avoids the global sum buffer. Launched with a 2-D block over (x, y) and
// gridDim.z = nz.
//
// SoA = false: cell-major layout, index cell*q + orientation (same as the host).
//   Neighboring threads read addresses q floats apart, so loads are strided.
// SoA = true:  orientation-major layout, index orientation*cells + cell.
//   Neighboring threads read neighboring addresses, so loads are coalesced.
// ---------------------------------------------------------------------------
__device__ inline std::size_t cell_index(const DeviceGrid &grid, int x, int y, int z) {
    return (static_cast<std::size_t>(z) * grid.ny + y) * grid.nx + x;
}

template <bool SoA>
__device__ inline std::size_t value_index(std::size_t cell, int orientation,
                                          std::size_t cells, int q) {
    return SoA ? static_cast<std::size_t>(orientation) * cells + cell
               : cell * static_cast<std::size_t>(q) + orientation;
}

template <bool SoA, typename T>
__global__ void evolve_fused(const T *eta, T *next, DeviceGrid grid,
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
        const float value = load(eta[value_index<SoA>(cell, orientation, cells, q)]);
        sum += value * value;
    }

    for (int orientation = 0; orientation < q; ++orientation) {
        const std::size_t index = value_index<SoA>(cell, orientation, cells, q);
        const float value = load(eta[index]);
        // Same term order as the CPU reference so results stay comparable.
        float laplacian = 0.0f;
        if (grid.nx > 1)
            laplacian += load(eta[value_index<SoA>(cxm, orientation, cells, q)]) +
                         load(eta[value_index<SoA>(cxp, orientation, cells, q)]) - 2.0f * value;
        if (grid.ny > 1)
            laplacian += load(eta[value_index<SoA>(cym, orientation, cells, q)]) +
                         load(eta[value_index<SoA>(cyp, orientation, cells, q)]) - 2.0f * value;
        if (grid.nz > 1)
            laplacian += load(eta[value_index<SoA>(czm, orientation, cells, q)]) +
                         load(eta[value_index<SoA>(czp, orientation, cells, q)]) - 2.0f * value;
        laplacian *= model.inverse_dx2;
        next[index] =
            from_float<T>(explicit_euler_update(model, value, sum - value * value, laplacian));
    }
}

__device__ inline int wrap(int i, int n) { return ((i % n) + n) % n; }

// Fused kernel with shared-memory tiling. For each orientation the block stages
// its (blockDim.x + 2) x (blockDim.y + 2) slice of the current z-plane, including a
// one-cell periodic halo, in shared memory, so each x/y neighbor value is read from
// global memory once per block instead of up to five times. The z neighbors are
// read directly from global memory.
// Dynamic shared memory: (blockDim.x + 2) * (blockDim.y + 2) floats.
template <bool SoA, typename T>
__global__ void evolve_tiled(const T *eta, T *next, DeviceGrid grid,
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
            const float value = load(eta[value_index<SoA>(cell, orientation, cells, grid.q)]);
            sum += value * value;
        }
    }

    const int t = (threadIdx.y + 1) * pitch + threadIdx.x + 1; // this cell in the tile
    for (int orientation = 0; orientation < grid.q; ++orientation) {
        __syncthreads(); // the previous orientation's tile is no longer being read
        for (int i = thread; i < tile_size; i += block_threads) {
            const int gx = wrap(x0 + i % pitch - 1, grid.nx);
            const int gy = wrap(y0 + i / pitch - 1, grid.ny);
            const auto neighbor = plane + static_cast<std::size_t>(gy) * grid.nx + gx;
            tile[i] = load(eta[value_index<SoA>(neighbor, orientation, cells, grid.q)]);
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
            laplacian += load(eta[value_index<SoA>(czm, orientation, cells, grid.q)]) +
                         load(eta[value_index<SoA>(czp, orientation, cells, grid.q)]) - 2.0f * value;
        laplacian *= model.inverse_dx2;
        next[value_index<SoA>(cell, orientation, cells, grid.q)] =
            from_float<T>(explicit_euler_update(model, value, sum - value * value, laplacian));
    }
}

} // namespace phasefield::cuda_detail
