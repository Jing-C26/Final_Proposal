#include "cuda_stream.cuh"

#include "cuda_support.cuh"
#include "phasefield/postprocess.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>

namespace phasefield::cuda_detail {
namespace {

using Clock = std::chrono::steady_clock;
using Shape = std::array<int, 3>;
using Point = std::array<int, 3>;
constexpr int x = 0, y = 1, z = 2;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Config local_config(const Config &global, Shape xyz) {
    auto local = global;
    local.nx = xyz[x];
    local.ny = xyz[y];
    local.nz = xyz[z];
    return local;
}

Shape padded_shape(const Shape &tile, const Shape &halo) {
    return {tile[x] + 2 * halo[x], tile[y] + 2 * halo[y], tile[z] + 2 * halo[z]};
}

struct TilePlan {
    Shape interior, halo, storage;
};

TilePlan plan_tiles(const Config &config, CudaUpdate update, std::size_t budget) {
    const Shape domain{config.nx, config.ny, config.nz};
    Shape tile = domain;
    Shape halo{};
    const auto fits = [&] {
        return dense_device_bytes(local_config(config, padded_shape(tile, halo)), update) <= budget;
    };
    if (fits())
        return {tile, halo, tile};

    // Prefer whole contiguous x/y planes. Trim y or x only when one z slab is still too large.
    for (int axis = z; axis >= x; --axis) {
        if (domain[axis] <= 3)
            continue; // a split axis with its two halo planes would not save memory
        halo[axis] = 1;
        tile[axis] = 1;
        if (!fits())
            continue;
        int low = 1, high = domain[axis] - 3;
        while (low < high) {
            const int candidate = low + (high - low + 1) / 2;
            tile[axis] = candidate;
            if (fits())
                low = candidate;
            else
                high = candidate - 1;
        }
        tile[axis] = low;
        return {tile, halo, padded_shape(tile, halo)};
    }
    throw std::invalid_argument("cuda_memory_limit_mib is smaller than the minimum CUDA tile and its halo");
}

int wrap(int coordinate, int extent) {
    if (coordinate < 0)
        return coordinate + extent;
    if (coordinate >= extent)
        return coordinate - extent;
    return coordinate;
}

std::size_t offset(const Shape &grid, int q, Point point) {
    return ((static_cast<std::size_t>(point[z]) * grid[y] + point[y]) * grid[x] + point[x]) * q;
}

class StreamBuffers {
  public:
    StreamBuffers(const Config &config, CudaUpdate update, const cudaDeviceProp &device,
                  std::size_t budget)
        : global_(config), device_(device), update_(update),
          domain_{config.nx, config.ny, config.nz}, plan_(plan_tiles(config, update, budget)),
          soa_(config.cuda_layout == CudaLayout::Soa),
          staging_(local_config(config, plan_.storage).values()),
          old_(staging_.size()), next_(staging_.size()) {
        if (update == CudaUpdate::TwoPass)
            sums_.emplace(old_.bytes() / (sizeof(float) * global_.q));
        // Only the last tile on each axis can be shorter, for at most eight launch shapes.
        for (unsigned int edge = 0; edge < launches_.size(); ++edge) {
            Shape interior = plan_.interior;
            bool exists = true;
            for (unsigned int axis = 0; axis < interior.size(); ++axis)
                if (edge & (1u << axis)) {
                    interior[axis] = domain_[axis] % plan_.interior[axis];
                    exists &= interior[axis] != 0;
                }
            if (exists)
                launches_[edge].emplace(prepare_dense_step(
                    local_config(global_, padded_shape(interior, plan_.halo)), update_, device_));
        }
    }

    std::size_t bytes() const {
        return old_.bytes() + next_.bytes() + (sums_ ? sums_->bytes() : 0);
    }
    const Shape &interior() const { return plan_.interior; }

    void advance(const std::vector<float> &old_field, std::vector<float> &new_field, Timing &timing) {
        Point start{};
        for (start[z] = 0; start[z] < domain_[z]; start[z] += std::min(plan_.interior[z], domain_[z]-start[z]))
            for (start[y] = 0; start[y] < domain_[y]; start[y] += std::min(plan_.interior[y], domain_[y]-start[y]))
                for (start[x] = 0; start[x] < domain_[x]; start[x] += std::min(plan_.interior[x], domain_[x]-start[x]))
                    advance_tile(start, old_field, new_field, timing);
    }

  private:
    void pack(Point start, const Shape &interior, const Shape &storage,
              const std::vector<float> &field) {
        const int q = global_.q;
        for (int k = 0; k < storage[z]; ++k)
            for (int j = 0; j < storage[y]; ++j) {
                const int gy = wrap(start[y] + j - plan_.halo[y], domain_[y]);
                const int gz = wrap(start[z] + k - plan_.halo[z], domain_[z]);
                auto *row = staging_.data() + offset(storage, q, {0,j,k});
                const auto *input = field.data() + offset(domain_, q, {0,gy,gz});
                std::copy_n(input + static_cast<std::size_t>(start[x]) * q,
                            static_cast<std::size_t>(interior[x]) * q, row + plan_.halo[x] * q);
                if (plan_.halo[x]) {
                    std::copy_n(input + static_cast<std::size_t>(wrap(start[x] - 1, domain_[x])) * q, q, row);
                    const int right = wrap(start[x] + interior[x], domain_[x]);
                    std::copy_n(input + static_cast<std::size_t>(right) * q, q,
                                row + static_cast<std::size_t>(interior[x] + 1) * q);
                }
            }
    }

    void unpack(Point start, const Shape &interior, const Shape &storage,
                std::vector<float> &field) {
        const int q = global_.q;
        for (int k = 0; k < interior[z]; ++k)
            for (int j = 0; j < interior[y]; ++j)
                std::copy_n(staging_.data() + offset(storage, q, {plan_.halo[x], j + plan_.halo[y], k + plan_.halo[z]}),
                            static_cast<std::size_t>(interior[x]) * q,
                            field.data() + offset(domain_, q, {start[x], start[y] + j, start[z] + k}));
    }

    void advance_tile(Point start, const std::vector<float> &old_field, std::vector<float> &new_field,
                      Timing &timing) {
        Shape interior = plan_.interior;
        unsigned int edge = 0;
        for (unsigned int axis = 0; axis < interior.size(); ++axis) {
            const int remaining = domain_[axis] - start[axis];
            if (remaining < interior[axis]) {
                interior[axis] = remaining;
                edge |= 1u << axis;
            }
        }

        const auto storage = padded_shape(interior, plan_.halo);
        const auto &launch = *launches_[edge];
        const auto bytes = launch.values * sizeof(float);
        auto begin = Clock::now();
        pack(start, interior, storage, old_field);
        auto *upload = soa_ ? next_.get() : old_.get();
        check(cudaMemcpy(upload, staging_.data(), bytes, cudaMemcpyHostToDevice), "upload CUDA tile");
        if (soa_)
            transpose_field(next_.get(), old_.get(), launch.cells, global_.q);
        check(cudaEventRecord(start_.get()), "start CUDA tile update");

        launch(old_.get(), next_.get(), sums_ ? sums_->get() : nullptr);
        check(cudaEventRecord(stop_.get()), "finish CUDA tile update");
        check(cudaEventSynchronize(stop_.get()), "wait for CUDA tile update");
        float kernel_ms = 0;
        check(cudaEventElapsedTime(&kernel_ms, start_.get(), stop_.get()), "time CUDA tile update");
        timing.evolution_ms += kernel_ms;

        const auto upload_and_kernel = elapsed(begin);
        timing.h2d_ms += std::max(0.0, upload_and_kernel - kernel_ms);
        begin = Clock::now();
        if (soa_)
            transpose_field(next_.get(), old_.get(), global_.q, launch.cells);
        check(cudaMemcpy(staging_.data(), soa_ ? old_.get() : next_.get(), bytes, cudaMemcpyDeviceToHost),
              "download CUDA tile");
        unpack(start, interior, storage, new_field);
        timing.d2h_ms += elapsed(begin);
    }

    const Config &global_;
    const cudaDeviceProp &device_;
    CudaUpdate update_;
    const Shape domain_;
    const TilePlan plan_;
    bool soa_;
    std::vector<float> staging_;
    DeviceBuffer<float> old_, next_;
    std::optional<DeviceBuffer<float>> sums_;
    std::array<std::optional<StepLaunch>, 8> launches_;
    Event start_, stop_;
};

} // namespace

std::size_t dense_device_bytes(const Config &config, CudaUpdate update) {
    const auto per_cell = sizeof(float) * (2ull * config.q + (update == CudaUpdate::TwoPass ? 1 : 0));
    if (config.cells() > std::numeric_limits<std::size_t>::max() / per_cell)
        return std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(config.cells() * per_cell);
}

void stream_dense(const Config &config, const cudaDeviceProp &device, std::size_t budget,
                  std::vector<float> &field, int &step, const SnapshotCallback &snapshot,
                  RunResult &result, const StreamStop &stop_after_step) {
    const auto save = [&] {
        const auto begin = Clock::now();
        emit_host_snapshot(config, step, field, snapshot);
        result.timing.snapshot_ms += elapsed(begin);
    };
    if (snapshot && config.snapshot_at(step) && step == 0)
        save();
    if (step == config.steps)
        return;

    const auto begin = Clock::now();
    StreamBuffers tiles(config, result.device.update, device, budget);
    std::vector<float> next(config.values());
    result.timing.device_setup_ms += elapsed(begin);
    const auto &shape = tiles.interior();
    result.device.tile_nx = shape[x];
    result.device.tile_ny = shape[y];
    result.device.tile_nz = shape[z];
    result.device.streamed_bytes = tiles.bytes();
    result.device.allocated_bytes = std::max(result.device.allocated_bytes, tiles.bytes());
    check(cudaMemGetInfo(&result.device.free_bytes, &result.device.total_bytes), "read streamed CUDA memory usage");

    while (step < config.steps) {
        tiles.advance(field, next, result.timing);
        field.swap(next);
        ++step;
        ++result.device.streamed_steps;
        if (stop_after_step && stop_after_step(step, field))
            return;
        if (snapshot && config.snapshot_at(step))
            save();
    }
}

} // namespace phasefield::cuda_detail
