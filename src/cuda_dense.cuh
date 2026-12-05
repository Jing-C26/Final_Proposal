#pragma once

#include "phasefield/model.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>

namespace phasefield::cuda_detail {

struct DeviceGrid {
    int nx;
    int ny;
    int nz;
    int q;
};

template <typename T> struct StepLaunch {
    using Kernel = void (*)(const StepLaunch &, const T *, T *, float *);

    DeviceGrid grid;
    ModelParameters model;
    std::size_t cells, values;
    dim3 blocks, threads;
    unsigned int sum_blocks = 0;
    std::size_t shared_bytes = 0;
    Kernel kernel = nullptr;

    void operator()(const T *eta, T *next, float *sums) const;
};

template <typename T>
StepLaunch<T> prepare_dense_step(const Config &config, CudaUpdate update, const cudaDeviceProp &device);

} // namespace phasefield::cuda_detail
