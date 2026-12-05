#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"

#include "cuda_snapshots.cuh"
#include "cuda_sparse.cuh"
#include "cuda_support.cuh"
#include "cuda_dense.cuh"
#include "cuda_stream.cuh"

#include <cuda_runtime.h>

#include <algorithm>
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


using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class SparseSwitch {
  public:
    SparseSwitch(const Config &config, RunResult &result, std::size_t budget)
        : config_(config), result_(result), budget_(budget),
          representable_(config.cells() < static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                         config.values() <= std::numeric_limits<std::uint32_t>::max()) {}

    bool due(int step) {
        if (!config_.cuda_sparse.enabled || step >= config_.steps ||
            step % config_.cuda_sparse.check_interval)
            return false;
        if (!representable_)
            skip();
        return representable_;
    }

    void skip() {
        ++result_.device.sparse.skipped_checks;
        confirmations_ = 0;
    }

    bool record(const cuda_detail::SparseProbe &probe, std::size_t probe_peak,
                std::size_t conversion_seed_bytes) {
        auto &reported = result_.device.sparse;
        ++reported.checks;
        reported.last_work_fraction = probe.work_fraction;
        reported.last_storage_fraction = probe.storage_fraction;
        reported.probe_extra_bytes = std::max(reported.probe_extra_bytes, probe.extra_bytes);
        reported.transition_peak_bytes = std::max(reported.transition_peak_bytes, probe_peak);

        const auto &policy = config_.cuda_sparse;
        const bool fits = conversion_seed_bytes <= budget_ && probe.steady_bytes <= budget_ &&
                          probe.conversion_bytes <= budget_ - conversion_seed_bytes;
        const bool eligible = fits && probe.work_fraction <= policy.work_fraction &&
                              probe.storage_fraction <= policy.storage_fraction;
        confirmations_ = eligible ? confirmations_ + 1 : 0;
        return confirmations_ >= policy.confirmations;
    }

  private:
    const Config &config_;
    RunResult &result_;
    std::size_t budget_;
    bool representable_;
    int confirmations_ = 0;
};

void save_sparse(const SnapshotCallback &snapshot, int step, std::vector<float> &host,
                 cuda_detail::SparseEvolution &field, RunResult &result) {
    const auto start = Clock::now();
    field.snapshot(step, host, snapshot);
    const double duration = ms_since(start);
    result.timing.snapshot_ms += duration;
    result.device.sparse.snapshot_ms += duration;
}

void finish_sparse(const Config &config, const cudaDeviceProp &device, std::size_t budget,
                   const SnapshotCallback &snapshot, int step, std::vector<float> &host,
                   std::unique_ptr<cuda_detail::SparseEvolution> field, RunResult &result) {
    cuda_detail::Event start, stop;
    auto &report = result.device.sparse;
    while (step < config.steps) {
        int length = config.steps - step;
        if (snapshot && config.snapshot_interval > 0)
            length = std::min(length, config.snapshot_interval - step % config.snapshot_interval);
        cuda_detail::check(cudaEventRecord(start.get()), "start sparse evolution segment");
        const int advanced = field->advance(length);
        cuda_detail::check(cudaEventRecord(stop.get()), "finish sparse evolution segment");
        const double evolution = event_ms(start, stop);
        result.timing.evolution_ms += evolution;
        report.evolution_ms += evolution;
        step += advanced;
        if (advanced < length)
            break;
        if (snapshot && config.snapshot_at(step))
            save_sparse(snapshot, step, host, *field, result);
    }

    const auto download = Clock::now();
    field->download(host);
    result.timing.d2h_ms += ms_since(download);
    report.allocated_bytes = field->bytes();
    report.sparse_peak_bytes = field->peak_bytes();
    report.growths = field->growths();
    report.compact_download_bytes = field->compact_download_bytes();
    if (step < config.steps) {
        // The last completed sparse state is intact. Continue with bounded device tiles.
        field.reset();
        cuda_detail::stream_dense(config, device, budget, host, step, snapshot, result);
    }
}

void run_streamed(const Config &config, const cudaDeviceProp &device, std::size_t budget,
                  const SnapshotCallback &snapshot, std::vector<float> &host, RunResult &result) {
    int step = 0;
    SparseSwitch detector(config, result, budget);
    std::optional<cuda_detail::SparseProbe> accepted;
    const auto check_host = [&](int current, const std::vector<float> &state) {
        if (!detector.due(current))
            return false;
        const auto begin = Clock::now();
        const auto probe = cuda_detail::probe_sparse_host(config, state);
        result.device.sparse.probe_ms += ms_since(begin);
        if (!detector.record(probe, result.device.streamed_bytes, 0))
            return false;
        accepted = probe;
        return true;
    };
    cuda_detail::stream_dense(config, device, budget, host, step, snapshot, result, check_host);
    if (!accepted)
        return;

    auto &report = result.device.sparse;
    const auto begin = Clock::now();
    auto field = cuda_detail::make_sparse_evolution(config, budget);
    field->upload(host, accepted->capacity);
    report.switch_step = step;
    report.conversion_ms = ms_since(begin);
    report.transition_peak_bytes = std::max(report.transition_peak_bytes, field->bytes());
    if (snapshot && config.snapshot_at(step))
        save_sparse(snapshot, step, host, *field, result);
    finish_sparse(config, device, budget, snapshot, step, host, std::move(field), result);
}

} // namespace

RunResult evolve_cuda(const Config &config, std::vector<float> eta,
                      const SnapshotCallback &on_snapshot) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    RunResult result;
    auto &timing = result.timing;
    timing.has_device = true;
    const bool soa = config.cuda_layout == CudaLayout::Soa;
    const CudaUpdate update = config.cuda_update == CudaUpdate::Auto ?
        (config.q <= config.cuda_threads ? CudaUpdate::BlockFused : CudaUpdate::TwoPass) :
        config.cuda_update;
    result.device.update = update;

    // Device setup: cudaFree(nullptr) forces CUDA context creation so that its
    // one-time cost is reported here rather than hidden in the first transfer.
    const auto setup_start = Clock::now();
    cuda_detail::check(cudaFree(nullptr), "CUDA context creation");
    int device = 0, memory_clock = 0, memory_bus = 0;
    cudaDeviceProp properties{};
    cuda_detail::check(cudaGetDevice(&device), "read CUDA device");
    cuda_detail::check(cudaGetDeviceProperties(&properties, device), "read CUDA device properties");
    cuda_detail::check(cudaDeviceGetAttribute(&memory_clock, cudaDevAttrMemoryClockRate, device),
                       "read CUDA memory clock");
    cuda_detail::check(cudaDeviceGetAttribute(&memory_bus, cudaDevAttrGlobalMemoryBusWidth, device),
                       "read CUDA memory bus");
    result.device.name = properties.name;
    result.device.peak_bandwidth_gbs = 2.0 * memory_clock * memory_bus / 8e6;
    const auto unlimited = std::numeric_limits<std::size_t>::max();
    auto budget = unlimited;
    if (config.cuda_memory_limit_mib > 0) {
        std::size_t free = 0;
        cuda_detail::check(cudaMemGetInfo(&free, &result.device.total_bytes), "read CUDA budget");
        budget = std::min(free, static_cast<std::size_t>(config.cuda_memory_limit_mib * 1048576.0));
        result.device.memory_budget_bytes = budget;
        const auto dense_bytes = cuda_detail::dense_device_bytes(config, update);
        const auto snapshots_bytes = on_snapshot && config.snapshot_interval > 0 ?
            cuda_detail::SnapshotStatistics::required_bytes(config) : 0;
        if (dense_bytes > budget || snapshots_bytes > budget - dense_bytes) {
            result.device.free_bytes = free;
            timing.device_setup_ms = ms_since(setup_start);
            run_streamed(config, properties, budget, on_snapshot, eta, result);
            result.eta = std::move(eta);
            return result;
        }
    }
    const auto launch = cuda_detail::prepare_dense_step(config, update, properties);
    std::optional<cuda_detail::DeviceBuffer<float>> device_eta(std::in_place, launch.values);
    std::optional<cuda_detail::DeviceBuffer<float>> device_next(std::in_place, launch.values);
    std::optional<cuda_detail::DeviceBuffer<float>> device_sums;
    if (update == CudaUpdate::TwoPass)
        device_sums.emplace(launch.cells);
    float *const sums = device_sums ? device_sums->get() : nullptr;
    std::optional<cuda_detail::DeviceSnapshots> snapshots;
    if (on_snapshot && config.snapshot_at(0))
        snapshots.emplace(config);
    result.device.allocated_bytes = device_eta->bytes() + device_next->bytes()
        + (device_sums ? device_sums->bytes() : 0)
        + (snapshots ? snapshots->device_bytes() : 0);
    cuda_detail::check(cudaMemGetInfo(&result.device.free_bytes, &result.device.total_bytes),
                       "read CUDA memory usage");
    cuda_detail::Event start;
    cuda_detail::Event stop;
    cuda_detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after setup");
    timing.device_setup_ms = ms_since(setup_start);

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord h2d start");
    cuda_detail::check(cudaMemcpy(device_eta->get(), eta.data(), device_eta->bytes(),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy host to device");
    if (soa) {
        cuda_detail::transpose_field(device_eta->get(), device_next->get(), launch.cells, config.q);
        device_eta->swap(*device_next);
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord h2d stop");
    timing.h2d_ms = event_ms(start, stop);

    // The host copy still holds the initial field, so step 0 needs no transfer.
    if (on_snapshot && config.snapshot_at(0)) {
        const auto begin = Clock::now();
        snapshots->emit(0, *device_eta, eta, *device_next, on_snapshot);
        timing.snapshot_ms += ms_since(begin);
    }

    const auto start_segment = [&] {
        cuda_detail::check(cudaEventRecord(start.get()), "start evolution segment");
    };
    const auto finish_segment = [&] {
        cuda_detail::check(cudaEventRecord(stop.get()), "finish evolution segment");
        return event_ms(start, stop);
    };
    auto &sparse_report = result.device.sparse;
    SparseSwitch detector(config, result, budget);
    std::unique_ptr<cuda_detail::SparseEvolution> sparse;
    const auto check_switch = [&](int step) {
        const auto probe_begin = Clock::now();
        const auto probe = cuda_detail::probe_sparse(config, device_eta->get(), device_next->get(),
            device_next->bytes(), budget - result.device.allocated_bytes);
        sparse_report.probe_ms += ms_since(probe_begin);
        if (!probe) {
            detector.skip();
            return;
        }
        if (!detector.record(*probe, result.device.allocated_bytes + probe->extra_bytes, device_eta->bytes()))
            return;

        const auto conversion_begin = Clock::now();
        // Only the current dense field is needed for conversion.
        device_next.reset();
        device_sums.reset();
        snapshots.reset();
        sparse = cuda_detail::make_sparse_evolution(config, budget);
        sparse->convert(device_eta->get(), probe->capacity);
        sparse_report.transition_peak_bytes = std::max(sparse_report.transition_peak_bytes,
            device_eta->bytes() + sparse->bytes());
        device_eta.reset();
        sparse_report.switch_step = step;
        sparse_report.conversion_ms = ms_since(conversion_begin);
    };
    int step = 0;
    start_segment();
    while (step < config.steps) {
        ++step;
        launch(device_eta->get(), device_next->get(), sums);
        device_eta->swap(*device_next);

        const bool save_snapshot = snapshots && config.snapshot_at(step);
        const bool check_sparse = detector.due(step);
        if (!save_snapshot && !check_sparse)
            continue;

        timing.evolution_ms += finish_segment();
        if (check_sparse)
            check_switch(step);

        if (save_snapshot) {
            if (sparse) {
                save_sparse(on_snapshot, step, eta, *sparse, result);
            } else {
                const auto begin = Clock::now();
                snapshots->emit(step, *device_eta, eta, *device_next, on_snapshot);
                timing.snapshot_ms += ms_since(begin);
            }
        }
        if (sparse)
            break;
        start_segment();
    }

    if (sparse) {
        finish_sparse(config, properties, budget, on_snapshot, step, eta, std::move(sparse), result);
    } else {
        timing.evolution_ms += finish_segment();
        cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord d2h start");
        if (soa)
            cuda_detail::transpose_field(device_eta->get(), device_next->get(), config.q, launch.cells);
        cuda_detail::check(cudaMemcpy(eta.data(), soa ? device_next->get() : device_eta->get(),
                                      device_eta->bytes(), cudaMemcpyDeviceToHost),
                           "cudaMemcpy device to host");
        cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord d2h stop");
        timing.d2h_ms = event_ms(start, stop);
    }

    result.eta = std::move(eta);
    return result;
}

} // namespace phasefield
