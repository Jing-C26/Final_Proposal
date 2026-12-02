#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"

#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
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

// Host-side layout conversion between cell-major (cell*q + orientation) 
// and orientation-major (orientation*cells + cell).
std::vector<float> to_orientation_major(const std::vector<float> &eta,
                                        std::size_t cells, int q) {
    std::vector<float> out(eta.size());
    for (std::size_t cell = 0; cell < cells; ++cell)
        for (int o = 0; o < q; ++o)
            out[static_cast<std::size_t>(o) * cells + cell] =
                eta[cell * static_cast<std::size_t>(q) + o];
    return out;
}

std::vector<float> to_cell_major(const std::vector<float> &eta, std::size_t cells,
                                 int q) {
    std::vector<float> out(eta.size());
    for (std::size_t cell = 0; cell < cells; ++cell)
        for (int o = 0; o < q; ++o)
            out[cell * static_cast<std::size_t>(q) + o] =
                eta[static_cast<std::size_t>(o) * cells + cell];
    return out;
}

} // namespace

RunResult evolve_cuda(const Config &config, std::vector<float> eta,
                      const SnapshotCallback &on_snapshot) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    const std::string &kernel = config.cuda_kernel;
    const bool naive = kernel == "naive";
    const bool soa = kernel == "fused_soa" || kernel == "tiled_soa";
    if (!naive && !soa && kernel != "fused_aos")
        throw std::invalid_argument("unknown cuda_kernel: " + kernel);

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    Timing timing;
    timing.has_device = true;
    RunResult result;

    if (soa)
        eta = to_orientation_major(eta, config.cells(), config.q);
    const auto host_view = [&]() {
        return soa ? to_cell_major(eta, config.cells(), config.q) : eta;
    };

    // Device setup: cudaFree(nullptr) forces CUDA context creation so that its
    // one-time cost is reported here rather than hidden in the first transfer.
    const auto setup_start = Clock::now();
    cuda_detail::check(cudaFree(nullptr), "CUDA context creation");
    int device = 0;
    cuda_detail::check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    cuda_detail::check(cudaGetDeviceProperties(&properties, device),
                       "cudaGetDeviceProperties");
    result.device.name = properties.name;
    result.device.total_bytes = properties.totalGlobalMem;
    // DDR: two transfers per memory clock (kHz) across the bus width (bits).
    result.device.peak_bandwidth_gbs = 2.0 * properties.memoryClockRate * 1e3 *
                                       (properties.memoryBusWidth / 8.0) / 1e9;

    cuda_detail::DeviceBuffer<float> device_eta(config.values());
    cuda_detail::DeviceBuffer<float> device_next(config.values());
    // Only the naive two-kernel version needs the per-cell sum buffer.
    cuda_detail::DeviceBuffer<float> device_sums(naive ? config.cells() : 1);
    result.device.allocated_bytes =
        device_eta.bytes() + device_next.bytes() + (naive ? device_sums.bytes() : 0);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cuda_detail::check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    result.device.free_bytes = free_bytes;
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
        on_snapshot(0, host_view());
        timing.snapshot_ms += ms(begin, Clock::now());
    }

    const cuda_detail::DeviceGrid grid{config.nx, config.ny, config.nz, config.q};
    const ModelParameters model = model_parameters(config);
    const int threads = config.cuda_threads;
    // naive: 1-D launches over cells and over values.
    const int cell_blocks = static_cast<int>((config.cells() + threads - 1) / threads);
    const int value_blocks = static_cast<int>((config.values() + threads - 1) / threads);
    // fused/tiled: 2-D blocks of 32 x (threads/32) over (x, y), one grid layer per z.
    const dim3 block2d(32, threads / 32);
    const dim3 grid2d((config.nx + block2d.x - 1) / block2d.x,
                      (config.ny + block2d.y - 1) / block2d.y, config.nz);
    const std::size_t tile_bytes = (block2d.x + 2) * (block2d.y + 2) * sizeof(float);

    const auto step_once = [&]() {
        if (naive) {
            cuda_detail::compute_sum_squares<<<cell_blocks, threads>>>(
                device_eta.get(), device_sums.get(), config.cells(), config.q);
            cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
            cuda_detail::evolve_step<<<value_blocks, threads>>>(
                device_eta.get(), device_next.get(), device_sums.get(), config.values(),
                grid, model);
        } else if (kernel == "fused_aos") {
            cuda_detail::evolve_fused<false><<<grid2d, block2d>>>(
                device_eta.get(), device_next.get(), grid, model);
        } else if (kernel == "fused_soa") {
            cuda_detail::evolve_fused<true><<<grid2d, block2d>>>(
                device_eta.get(), device_next.get(), grid, model);
        } else {
            cuda_detail::evolve_tiled_soa<<<grid2d, block2d, tile_bytes>>>(
                device_eta.get(), device_next.get(), grid, model);
        }
        cuda_detail::check(cudaGetLastError(), "evolution kernel launch");
        device_eta.swap(device_next);
    };

    // Evolution time is accumulated between snapshots so snapshot copies and file
    // I/O are excluded. Snapshot cost is reported separately as snapshot_ms.
    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord evolution start");
    for (int step = 1; step <= config.steps; ++step) {
        step_once();

        if (on_snapshot && config.snapshot_at(step)) {
            cuda_detail::check(cudaEventRecord(stop.get()),
                               "cudaEventRecord evolution segment stop");
            timing.evolution_ms += event_ms(start, stop);

            const auto begin = Clock::now();
            cuda_detail::check(cudaMemcpy(eta.data(), device_eta.get(), device_eta.bytes(),
                                          cudaMemcpyDeviceToHost),
                               "cudaMemcpy snapshot device to host");
            on_snapshot(step, host_view());
            timing.snapshot_ms += ms(begin, Clock::now());

            cuda_detail::check(cudaEventRecord(start.get()),
                               "cudaEventRecord evolution segment start");
        }
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord evolution stop");
    timing.evolution_ms += event_ms(start, stop);
    // Surface any asynchronous kernel fault here rather than in a later call.
    cuda_detail::check(cudaDeviceSynchronize(), "evolution kernels");

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord d2h start");
    cuda_detail::check(cudaMemcpy(eta.data(), device_eta.get(), device_eta.bytes(),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy device to host");
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord d2h stop");
    timing.d2h_ms = event_ms(start, stop);

    result.eta = soa ? to_cell_major(eta, config.cells(), config.q) : std::move(eta);
    result.timing = timing;
    return result;
}

} // namespace phasefield
