#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/model.hpp"
#include "phasefield/postprocess.hpp"

#include "cuda_field_transfer.cuh"
#include "cuda_snapshots.cuh"
#include "cuda_support.cuh"
#include "model_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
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

template <bool SoA, typename T>
void launch_step(const T *eta, T *next, float *sums, std::size_t cells,
                 std::size_t values, int threads, const std::string &update,
                 cuda_detail::DeviceGrid grid, ModelParameters model) {
    if (update == "block_fused") {
        // x indexes orientations and y indexes complete cells in the block.
        const dim3 block(grid.q, threads / grid.q);
        const auto blocks = static_cast<unsigned int>((cells + block.y - 1) / block.y);
        const auto shared_bytes = (block.x + 1) * block.y * sizeof(float);
        if (values <= std::numeric_limits<unsigned int>::max())
            cuda_detail::evolve_with_local_sums<SoA><<<blocks, block, shared_bytes>>>(
                eta, next, static_cast<unsigned int>(cells), grid, model);
        else
            cuda_detail::evolve_with_local_sums<SoA><<<blocks, block, shared_bytes>>>(
                eta, next, cells, grid, model);
    } else if (update == "two_pass") {
        const auto cell_blocks = static_cast<int>((cells + threads - 1) / threads);
        const auto value_blocks = static_cast<int>((values + threads - 1) / threads);
        cuda_detail::compute_sum_squares<SoA><<<cell_blocks, threads>>>(eta, sums, cells, grid.q);
        cuda_detail::check(cudaGetLastError(), "compute_sum_squares kernel launch");
        if (values <= std::numeric_limits<unsigned int>::max())
            cuda_detail::evolve_step<SoA><<<value_blocks, threads>>>(
                eta, next, sums, static_cast<unsigned int>(values),
                static_cast<unsigned int>(cells), grid, model);
        else
            cuda_detail::evolve_step<SoA><<<value_blocks, threads>>>(
                eta, next, sums, values, cells, grid, model);
    } else {
        const dim3 block(32, threads / 32);
        const dim3 blocks((grid.nx + block.x - 1) / block.x,
                          (grid.ny + block.y - 1) / block.y, grid.nz);
        if (update == "cell_fused")
            cuda_detail::evolve_fused<SoA><<<blocks, block>>>(eta, next, grid, model);
        else {
            const auto shared_bytes = (block.x + 2) * (block.y + 2) * sizeof(float);
            cuda_detail::evolve_tiled<SoA><<<blocks, block, shared_bytes>>>(eta, next, grid, model);
        }
    }
    cuda_detail::check(cudaGetLastError(), "evolution kernel launch");
}

// T is the device storage type: float (fp32), __half (fp16), or std::uint16_t
// (fixed16). Kernels always compute in FP32; 16-bit storage only halves the
// bytes stored and moved per value.
template <typename T>
RunResult evolve_on_device(const Config &config, std::vector<float> eta,
                           const SnapshotCallback &on_snapshot) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    Timing timing;
    timing.has_device = true;
    RunResult result;
    const bool soa = config.cuda_layout == "soa";
    const int threads = config.cuda_threads;
    const std::string update = config.cuda_update == "auto" ?
        (config.q <= threads ? "block_fused" : "two_pass") : config.cuda_update;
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
    if (threads > properties.maxThreadsPerBlock)
        throw std::invalid_argument("cuda_threads exceeds the device block limit");
    if ((update == "cell_fused" || update == "tiled") &&
        ((static_cast<std::size_t>(config.ny) + threads / 32 - 1) / (threads / 32) >
             static_cast<std::size_t>(properties.maxGridSize[1]) ||
         config.nz > properties.maxGridSize[2]))
        throw std::invalid_argument("selected spatial CUDA strategy exceeds device grid dimensions");
    cuda_detail::DeviceBuffer<T> device_eta(config.values());
    cuda_detail::DeviceBuffer<T> device_next(config.values());
    const auto cells = config.cells();
    const auto values = config.values();
    std::optional<cuda_detail::DeviceBuffer<float>> device_sums;
    if (update == "two_pass")
        device_sums.emplace(cells);
    const bool save_snapshots = on_snapshot && config.snapshot_at(0);
    const bool save_full_fields = config.write_field || (save_snapshots && config.snapshot_fields);
    const FieldEncoding packing = std::is_same_v<T, float> && save_full_fields
        ? field_encoding(config.field_output) : FieldEncoding::fp32;
    cuda_detail::DeviceFieldDownload download(packing, values);
    const bool final_snapshot = save_snapshots && config.needs_final_snapshot();
    const bool packed_final = download.packs_fp32() &&
        (config.write_field || (final_snapshot && config.snapshot_fields));
    std::optional<cuda_detail::DeviceSnapshots> snapshots;
    if (save_snapshots || packed_final)
        snapshots.emplace(config);
    result.device.allocated_bytes = device_eta.bytes() + device_next.bytes()
        + (device_sums ? device_sums->bytes() : 0)
        + download.device_bytes() + (snapshots ? snapshots->device_bytes() : 0);
    cuda_detail::check(cudaMemGetInfo(&result.device.free_bytes, &result.device.total_bytes),
                       "read CUDA memory usage");
    cuda_detail::Event start;
    cuda_detail::Event stop;
    cuda_detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after setup");
    timing.device_setup_ms = ms(setup_start, Clock::now());

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord h2d start");
    PackedField initial_snapshot;
    const bool save_initial = save_snapshots && config.snapshot_fields;
    cuda_detail::copy_field_to_device(eta.data(), device_eta.get(), values,
                                     save_initial ? &initial_snapshot : nullptr);
    if (soa) {
        cuda_detail::transpose_field(device_eta.get(), device_next.get(), cells, config.q);
        device_eta.swap(device_next);
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord h2d stop");
    timing.h2d_ms = event_ms(start, stop);
    result.device.field_upload_bytes = values * sizeof(T);
    if constexpr (!std::is_same_v<T, float>)
        std::vector<float>().swap(eta); // the GPU and future snapshots use packed storage

    // Snapshot statistics start from the field as stored on the GPU.
    if (save_snapshots) {
        const auto begin = Clock::now();
        snapshots->emit(0, device_eta, eta, device_next, download, on_snapshot, &initial_snapshot);
        timing.snapshot_ms += ms(begin, Clock::now());
    }

    if (packed_final)
        std::vector<float>().swap(eta); // subsequent full fields are downloaded packed

    const cuda_detail::DeviceGrid grid{config.nx, config.ny, config.nz, config.q};
    const ModelParameters model = model_parameters(config);

    // Evolution time is accumulated between snapshots so snapshot copies and file
    // I/O are excluded. Snapshot cost is reported separately as snapshot_ms.
    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord evolution start");
    for (int step = 1; step <= config.steps; ++step) {
        float *sums = device_sums ? device_sums->get() : nullptr;
        if (soa)
            launch_step<true>(device_eta.get(), device_next.get(), sums,
                              cells, values, threads, update, grid, model);
        else
            launch_step<false>(device_eta.get(), device_next.get(), sums,
                               cells, values, threads, update, grid, model);
        device_eta.swap(device_next);

        if (save_snapshots && config.snapshot_at(step)) {
            cuda_detail::check(cudaEventRecord(stop.get()),
                               "cudaEventRecord evolution segment stop");
            timing.evolution_ms += event_ms(start, stop);

            const auto begin = Clock::now();
            snapshots->emit(step, device_eta, eta, device_next, download, on_snapshot);
            timing.snapshot_ms += ms(begin, Clock::now());

            cuda_detail::check(cudaEventRecord(start.get()),
                               "cudaEventRecord evolution segment start");
        }
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord evolution stop");
    timing.evolution_ms += event_ms(start, stop);

    // A packed copy of an FP32 field is only for output. Compute final
    // statistics from the original field before starting the transfer timer.
    double final_mean = 0.0;
    if (packed_final) {
        if constexpr (std::is_same_v<T, float>) {
            const auto begin = Clock::now();
            final_mean = snapshots->summarize(device_eta.get(), final_snapshot);
            if (final_snapshot && config.snapshot_orientations)
                result.final_orientation_tags = snapshots->take_tags();
            timing.analysis_ms += ms(begin, Clock::now());
        }
    }

    std::vector<float> midplane;
    if (packed_final)
        midplane.resize(static_cast<std::size_t>(config.nx) * config.ny * config.q);

    cuda_detail::check(cudaEventRecord(start.get()), "cudaEventRecord d2h start");
    const auto *source = cuda_detail::cell_major_field(device_eta, device_next, soa, cells, config.q);
    if (packed_final)
        download.copy(source, eta, result.packed_eta, values, std::isfinite(final_mean));
    else
        download.copy_native(source, eta, result.packed_eta, values);
    if constexpr (std::is_same_v<T, float>) {
        if (packed_final) {
            cuda_detail::download_field(source + (config.nz / 2) * midplane.size(),
                                        midplane.data(), midplane.size());
            result.device.midplane_download_bytes = midplane.size() * sizeof(float);
        } else {
            result.eta = std::move(eta);
        }
    }
    cuda_detail::check(cudaEventRecord(stop.get()), "cudaEventRecord d2h stop");
    timing.d2h_ms = event_ms(start, stop);
    result.device.field_download_bytes = download.transferred_bytes();

    if (packed_final) {
        const auto begin = Clock::now();
        result.device_analysis = FieldAnalysis{final_mean, midplane_image(config, midplane, 0)};
        timing.analysis_ms += ms(begin, Clock::now());
    }
    result.timing = timing;
    return result;
}

} // namespace

RunResult evolve_cuda(const Config &config, std::vector<float> eta,
                      const SnapshotCallback &on_snapshot) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");
    if (config.cuda_storage == "fp16")
        return evolve_on_device<__half>(config, std::move(eta), on_snapshot);
    if (config.cuda_storage == "fixed16")
        return evolve_on_device<std::uint16_t>(config, std::move(eta), on_snapshot);
    return evolve_on_device<float>(config, std::move(eta), on_snapshot);
}

} // namespace phasefield
