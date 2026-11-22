#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"

#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace phasefield {

RunResult evolve_cuda(const Config &config, std::vector<float> eta) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    cuda_detail::DeviceBuffer<float> device_eta(config.values());
    cuda_detail::DeviceBuffer<float> device_next(config.values());
    cuda_detail::DeviceBuffer<float> device_sums(config.cells());
    cuda_detail::check(cudaMemcpy(device_eta.get(), eta.data(), device_eta.bytes(),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy host to device");

    const cuda_detail::DeviceGrid grid{config.nx, config.ny, config.nz, config.q};
    const ModelParameters model = model_parameters(config);
    constexpr int threads = 256;
    const int cell_blocks =
        static_cast<int>((config.cells() + threads - 1) / threads);
    const int value_blocks =
        static_cast<int>((config.values() + threads - 1) / threads);
    cuda_detail::Event start;
    cuda_detail::Event stop;
    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord start");
    for (int step = 1; step <= config.steps; ++step) {
        cuda_detail::compute_sum_squares<<<cell_blocks, threads>>>(
            device_eta.get(), device_sums.get(), config.cells(), config.q);
        cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
        cuda_detail::evolve_step<<<value_blocks, threads>>>(
            device_eta.get(), device_next.get(), device_sums.get(), config.values(), grid,
            model);
        cuda_detail::check(cudaGetLastError(), "evolve_step kernel launch");
        device_eta.swap(device_next);
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord stop");
    cuda_detail::check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize stop");

    float evolution_ms = 0.0f;
    cuda_detail::check(cudaEventElapsedTime(&evolution_ms, start.get(), stop.get()),
                       "cudaEventElapsedTime");
    cuda_detail::check(cudaMemcpy(eta.data(), device_eta.get(), device_eta.bytes(),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy device to host");
    return {std::move(eta), static_cast<double>(evolution_ms)};
}

} // namespace phasefield
