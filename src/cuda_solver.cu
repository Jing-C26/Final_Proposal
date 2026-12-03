#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"

#include "cuda_snapshots.cuh"
#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace phasefield {
namespace {

// Elapsed time between two recorded events; waits for the second to complete.
double event_ms(const cuda_detail::Event &start, const cuda_detail::Event &stop) {
    cuda_detail::check(cudaEventSynchronize(stop.get()), "cudaEventSynchronize");
    float elapsed = 0.0f;
    cuda_detail::check(cudaEventElapsedTime(&elapsed, start.get(), stop.get()),
                       "cudaEventElapsedTime");
    return static_cast<double>(elapsed);
}

constexpr int threads = 256;

void launch_step(const float *eta, float *next, float *sums, std::size_t cells,
                 std::size_t values, int cell_blocks, int value_blocks,
                 cuda_detail::DeviceGrid grid, ModelParameters model) {
    if (sums == nullptr) {
        // x indexes orientations and y indexes complete cells in the block.
        const dim3 block(grid.q, threads / grid.q);
        const auto blocks = static_cast<unsigned int>((cells + block.y - 1) / block.y);
        const auto shared_bytes = (block.x + 1) * block.y * sizeof(float);
        if (values <= std::numeric_limits<unsigned int>::max())
            cuda_detail::evolve_with_local_sums<<<blocks, block, shared_bytes>>>(
                eta, next, static_cast<unsigned int>(cells), grid, model);
        else
            cuda_detail::evolve_with_local_sums<<<blocks, block, shared_bytes>>>(
                eta, next, cells, grid, model);
    } else {
        cuda_detail::compute_sum_squares<<<cell_blocks, threads>>>(eta, sums, cells, grid.q);
        cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
        if (values <= std::numeric_limits<unsigned int>::max())
            cuda_detail::evolve_step<<<value_blocks, threads>>>(
                eta, next, sums, static_cast<unsigned int>(values), grid, model);
        else
            cuda_detail::evolve_step<<<value_blocks, threads>>>(eta, next, sums, values, grid, model);
    }
    cuda_detail::check(cudaGetLastError(), "evolution kernel launch");
}

} // namespace

RunResult evolve_cuda(const Config &config, std::vector<float> eta,
                      const SnapshotCallback &on_snapshot) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    Timing timing;
    timing.has_device = true;

    // Device setup: cudaFree(nullptr) forces CUDA context creation so that its
    // one-time cost is reported here rather than hidden in the first transfer.
    const auto setup_start = Clock::now();
    cuda_detail::check(cudaFree(nullptr), "CUDA context creation");
    cuda_detail::DeviceBuffer<float> device_eta(config.values());
    cuda_detail::DeviceBuffer<float> device_next(config.values());
    const auto cells = config.cells();
    const auto values = config.values();
    std::optional<cuda_detail::DeviceBuffer<float>> device_sums;
    // Once a cell no longer fits into one block's orientation lanes,
    // compute the sums separately.
    if (config.q > threads)
        device_sums.emplace(cells);
    const int cell_blocks = static_cast<int>((cells + threads - 1) / threads);
    const int value_blocks = static_cast<int>((values + threads - 1) / threads);
    std::optional<cuda_detail::DeviceSnapshots> snapshots;
    if (on_snapshot && config.snapshot_at(0))
        snapshots.emplace(config);
    cuda_detail::Event start;
    cuda_detail::Event stop;
    cuda_detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after setup");
    timing.device_setup_ms = ms(setup_start, Clock::now());

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord h2d start");
    cuda_detail::check(cudaMemcpy(device_eta.get(), eta.data(), device_eta.bytes(),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy host to device");
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord h2d stop");
    timing.h2d_ms = event_ms(start, stop);

    // The host copy still holds the initial field, so step 0 needs no transfer.
    if (on_snapshot && config.snapshot_at(0)) {
        const auto begin = Clock::now();
        snapshots->emit(0, device_eta, eta, on_snapshot);
        timing.snapshot_ms += ms(begin, Clock::now());
    }

    const cuda_detail::DeviceGrid grid{config.nx, config.ny, config.nz, config.q};
    const ModelParameters model = model_parameters(config);

    // Evolution time is accumulated between snapshots so snapshot copies and file
    // I/O are excluded. Snapshot cost is reported separately as snapshot_ms.
    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord evolution start");
    for (int step = 1; step <= config.steps; ++step) {
        launch_step(device_eta.get(), device_next.get(), device_sums ? device_sums->get() : nullptr,
                    cells, values, cell_blocks, value_blocks, grid, model);
        device_eta.swap(device_next);

        if (on_snapshot && config.snapshot_at(step)) {
            cuda_detail::check(cudaEventRecord(stop.get()),
                               "cudaEventRecord evolution segment stop");
            timing.evolution_ms += event_ms(start, stop);

            const auto begin = Clock::now();
            snapshots->emit(step, device_eta, eta, on_snapshot);
            timing.snapshot_ms += ms(begin, Clock::now());

            cuda_detail::check(cudaEventRecord(start.get()),
                               "cudaEventRecord evolution segment start");
        }
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord evolution stop");
    timing.evolution_ms += event_ms(start, stop);

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord d2h start");
    cuda_detail::check(cudaMemcpy(eta.data(), device_eta.get(), device_eta.bytes(),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy device to host");
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord d2h stop");
    timing.d2h_ms = event_ms(start, stop);

    RunResult result;
    result.eta = std::move(eta);
    result.timing = timing;
    return result;
}

} // namespace phasefield
