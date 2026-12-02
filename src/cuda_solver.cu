#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"

#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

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
using SnapshotReduction = cub::BlockReduce<double, threads>;

template <bool WriteOrientations>
__global__ void snapshot_partials(const float *eta, std::size_t cells, int q,
                                  float min_eta, std::int8_t *orientations,
                                  int *invalid, double *partials) {
    const std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double sum = 0.0;
    if (cell < cells) {
        const float *values = eta + cell * q;
        [[maybe_unused]] float largest = values[0];
        [[maybe_unused]] int winner = 0;
        [[maybe_unused]] bool valid = true;
        for (int orientation = 0; orientation < q; ++orientation) {
            const float value = values[orientation];
            const double amplitude = value;
            sum += amplitude * amplitude;
            if constexpr (WriteOrientations) {
                valid &= isfinite(value);
                if (value > largest) {
                    largest = value;
                    winner = orientation;
                }
            }
        }
        if constexpr (WriteOrientations) {
            if (!valid)
                atomicExch(invalid, 1);
            orientations[cell] = largest >= min_eta ? static_cast<std::int8_t>(winner) : -1;
        }
    }
    __shared__ SnapshotReduction::TempStorage scratch;
    const double total = SnapshotReduction(scratch).Sum(sum);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = total;
}

__global__ void finish_snapshot_sum(const double *partials, int blocks, double *sum) {
    double local = 0.0;
    for (int block = threadIdx.x; block < blocks; block += blockDim.x)
        local += partials[block];
    __shared__ SnapshotReduction::TempStorage scratch;
    const double total = SnapshotReduction(scratch).Sum(local);
    if (threadIdx.x == 0)
        *sum = total;
}

class DeviceSnapshots {
  public:
    DeviceSnapshots(const Config &config, int blocks)
        : config_(config), blocks_(blocks), partials_(blocks), sum_(1) {
        if (config.snapshot_orientations) {
            tags_.emplace(config.cells());
            invalid_.emplace(1);
            host_tags_.resize(config.cells());
        }
    }

    void emit(int step, const cuda_detail::DeviceBuffer<float> &field,
              std::vector<float> &host, const SnapshotCallback &callback) {
        using cuda_detail::check;
        if (tags_) {
            check(cudaMemset(invalid_->get(), 0, sizeof(int)), "clear invalid snapshot flag");
            snapshot_partials<true><<<blocks_, threads>>>(field.get(), config_.cells(),
                config_.q, config_.orientation_min_eta, tags_->get(), invalid_->get(), partials_.get());
        } else {
            snapshot_partials<false><<<blocks_, threads>>>(field.get(), config_.cells(),
                config_.q, 0.0f, nullptr, nullptr, partials_.get());
        }
        check(cudaGetLastError(), "snapshot statistics kernel launch");
        finish_snapshot_sum<<<1, threads>>>(partials_.get(), blocks_, sum_.get());
        check(cudaGetLastError(), "finish snapshot sum kernel launch");
        double phi = 0.0;
        check(cudaMemcpy(&phi, sum_.get(), sizeof(phi), cudaMemcpyDeviceToHost),
              "copy snapshot mean phi sum");
        if (tags_) {
            int invalid = 0;
            check(cudaMemcpy(&invalid, invalid_->get(), sizeof(invalid), cudaMemcpyDeviceToHost),
                  "read invalid snapshot flag");
            if (invalid)
                throw std::runtime_error("non-finite eta in orientation snapshot");
            check(cudaMemcpy(host_tags_.data(), tags_->get(), tags_->bytes(), cudaMemcpyDeviceToHost),
                  "copy snapshot orientations");
        }
        if (config_.snapshot_fields && step != 0)
            check(cudaMemcpy(host.data(), field.get(), field.bytes(), cudaMemcpyDeviceToHost),
                  "copy full snapshot field");
        callback(step, {phi / static_cast<double>(config_.cells()),
                        config_.snapshot_fields ? &host : nullptr,
                        tags_ ? &host_tags_ : nullptr});
    }

  private:
    const Config &config_;
    int blocks_;
    cuda_detail::DeviceBuffer<double> partials_, sum_;
    std::optional<cuda_detail::DeviceBuffer<std::int8_t>> tags_;
    std::optional<cuda_detail::DeviceBuffer<int>> invalid_;
    std::vector<std::int8_t> host_tags_;
};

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
    cuda_detail::DeviceBuffer<float> device_sums(config.cells());
    const auto cells = config.cells();
    const auto values = config.values();
    const int cell_blocks = static_cast<int>((cells + threads - 1) / threads);
    const int value_blocks = static_cast<int>((values + threads - 1) / threads);
    std::optional<DeviceSnapshots> snapshots;
    if (on_snapshot && config.snapshot_at(0))
        snapshots.emplace(config, cell_blocks);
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
        cuda_detail::compute_sum_squares<<<cell_blocks, threads>>>(
            device_eta.get(), device_sums.get(), cells, config.q);
        cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
        if (values <= std::numeric_limits<unsigned int>::max())
            cuda_detail::evolve_step<<<value_blocks, threads>>>(
                device_eta.get(), device_next.get(), device_sums.get(),
                static_cast<unsigned int>(values), grid, model);
        else
            cuda_detail::evolve_step<<<value_blocks, threads>>>(
                device_eta.get(), device_next.get(), device_sums.get(), values, grid, model);
        cuda_detail::check(cudaGetLastError(), "evolve_step kernel launch");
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
