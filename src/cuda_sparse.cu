#include "cuda_sparse.cuh"

#include "cuda_snapshots.cuh"

#include "cuda_support.cuh"
#include "phasefield/model.hpp"

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <limits>
#include <type_traits>
#include <stdexcept>

namespace phasefield::cuda_detail {
namespace {

using Offset = std::uint32_t;
constexpr int kernel_threads = 128;
constexpr int batch_steps = 64;

struct Grid {
    int nx, ny, nz, q;
    Offset cells;
    Offset values;
    unsigned int words;
};

Grid grid_for(const Config &config) {
    return {config.nx, config.ny, config.nz, config.q, static_cast<Offset>(config.cells()),
            static_cast<Offset>(config.values()), (static_cast<unsigned int>(config.q) + 31) / 32};
}

template <typename Channel> struct Rows {
    Offset *offsets;
    Offset *lengths;
    Channel *channels;
    float *values;
    Offset capacity;
};

template <typename Channel> struct SparseSnapshotRows {
    static constexpr bool implicit_zeros = true;
    Rows<Channel> rows;

    __device__ Offset begin(std::size_t cell) const { return rows.offsets[cell]; }
    __device__ Offset end(std::size_t cell, Offset first) const { return first + rows.lengths[cell]; }
    __device__ SnapshotSample sample(std::size_t, Offset position) const {
        return {rows.values[position], static_cast<int>(rows.channels[position])};
    }
};

template <typename Channel> struct Buffers {
    DeviceBuffer<Offset> offsets;
    DeviceBuffer<Offset> lengths;
    DeviceBuffer<Channel> channels;
    DeviceBuffer<float> values;

    Buffers(Offset cells, Offset capacity)
        : offsets(cells + 1), lengths(cells), channels(capacity), values(capacity),
          capacity(capacity) {}

    Rows<Channel> view() {
        return {offsets.get(), lengths.get(), channels.get(), values.get(), capacity};
    }

    std::size_t bytes() const {
        return offsets.bytes() + lengths.bytes() + channels.bytes() + values.bytes();
    }

    Offset capacity;
};

struct BatchFailure {
    Offset required = 0;
    int step = 0;
};

unsigned int blocks(Offset cells) {
    return (cells + kernel_threads - 1) / kernel_threads;
}

__host__ __device__ void neighbors(Offset cell, Grid grid, Offset (&adjacent)[7]) {
    const Offset x = cell % grid.nx;
    const Offset row = cell / grid.nx;
    const Offset y = row % grid.ny;
    const Offset z = row / grid.ny;
    const Offset sy = grid.nx;
    const Offset sz = sy * grid.ny;
    adjacent[0] = cell;
    adjacent[1] = x == 0 ? cell + sy - 1 : cell - 1;
    adjacent[2] = x + 1 == sy ? cell - sy + 1 : cell + 1;
    adjacent[3] = y == 0 ? cell + sy * (grid.ny - 1) : cell - sy;
    adjacent[4] = y + 1 == static_cast<Offset>(grid.ny) ? cell - sy * (grid.ny - 1) : cell + sy;
    adjacent[5] = z == 0 ? cell + sz * (grid.nz - 1) : cell - sz;
    adjacent[6] = z + 1 == static_cast<Offset>(grid.nz) ? cell - sz * (grid.nz - 1) : cell + sz;
}

__host__ __device__ bool retained(float value, float threshold) {
    return !(fabsf(value) <= threshold);
}

__device__ float dense_value(const float *field, Offset cell, unsigned int channel,
                             Grid grid, bool soa) {
    const Offset index = soa ? channel * grid.cells + cell : cell * grid.q + channel;
    return field[index];
}

// Lay out masks by word so adjacent GPU threads write adjacent cells.
__global__ void dense_support(const float *field, Grid grid, bool soa, float threshold,
                              Offset *masks, Offset *counts) {
    const Offset cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= grid.cells)
        return;
    Offset count = 0;
    for (unsigned int word = 0; word < grid.words; ++word) {
        Offset mask = 0;
        const auto begin = word * 32;
        const auto end = min(begin + 32, static_cast<unsigned int>(grid.q));
        for (auto channel = begin; channel < end; ++channel)
            if (retained(dense_value(field, cell, channel, grid, soa), threshold))
                mask |= 1u << (channel - begin);
        masks[word * grid.cells + cell] = mask;
        count += __popc(mask);
    }
    counts[cell] = count;
}

__global__ void count_dense_candidates(Grid grid, const Offset *masks, Offset *counts) {
    const Offset cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= grid.cells)
        return;
    Offset adjacent[7];
    neighbors(cell, grid, adjacent);
    Offset count = 0;
    for (unsigned int word = 0; word < grid.words; ++word) {
        Offset mask = masks[word * grid.cells + cell];
        #pragma unroll
        for (int i = 1; i < 7; ++i)
            mask |= masks[word * grid.cells + adjacent[i]];
        count += __popc(mask);
    }
    counts[cell] = count;
}

template <typename Channel>
__global__ void pack_dense(const float *dense, Grid grid, bool soa, const Offset *masks,
                           const Offset *offsets, Rows<Channel> sparse) {
    const Offset cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= grid.cells)
        return;
    const Offset first = offsets[cell];
    sparse.offsets[cell] = first;
    Offset cursor = first;
    for (unsigned int word = 0; word < grid.words; ++word) {
        Offset mask = masks[word * grid.cells + cell];
        while (mask) {
            const unsigned int channel = word * 32 + __ffs(mask) - 1;
            mask &= mask - 1;
            sparse.channels[cursor] = static_cast<Channel>(channel);
            sparse.values[cursor++] = dense_value(dense, cell, channel, grid, soa);
        }
    }
    sparse.lengths[cell] = cursor - first;
    if (cell == 0)
        sparse.offsets[grid.cells] = offsets[grid.cells];
}

template <typename Channel>
__device__ void row_ranges(Rows<Channel> rows, const Offset (&adjacent)[7],
                           Offset (&cursor)[7], Offset (&end)[7]) {
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        cursor[i] = rows.offsets[adjacent[i]];
        end[i] = cursor[i] + rows.lengths[adjacent[i]];
    }
}

template <typename Channel>
__global__ void plan_sparse(Rows<Channel> field, Grid grid, Offset *masks, Offset *counts,
                            const BatchFailure *failure) {
    const Offset cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= grid.cells || failure->required)
        return;

    Offset adjacent[7], cursor[7], end[7];
    neighbors(cell, grid, adjacent);
    row_ranges(field, adjacent, cursor, end);
    Offset count = 0;
    for (unsigned int word = 0; word < grid.words; ++word) {
        const unsigned int upper = (word + 1) * 32;
        Offset mask = 0;
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            while (cursor[i] < end[i] && field.channels[cursor[i]] < upper) {
                const auto channel = field.channels[cursor[i]++];
                mask |= 1u << (channel % 32);
            }
        }
        masks[word * grid.cells + cell] = mask;
        count += __popc(mask);
    }
    counts[cell] = count;
}

template <typename Channel>
__global__ void evolve_sparse(Rows<Channel> field, Rows<Channel> next, Grid grid,
                              const Offset *masks, const Offset *planned,
                              ModelParameters model, float threshold,
                              BatchFailure *failure, int step) {
    const Offset cell = blockIdx.x * blockDim.x + threadIdx.x;
    const Offset needed = planned[grid.cells];
    if (needed > next.capacity) {
        // This branch is uniform. Only one thread reads or writes the failure record here.
        if (cell == 0 && !failure->required)
            *failure = {needed, step};
        return;
    }
    if (cell >= grid.cells || failure->required)
        return;

    Offset adjacent[7], cursor[7], end[7];
    neighbors(cell, grid, adjacent);
    row_ranges(field, adjacent, cursor, end);
    float sum = 0.0f;
    for (Offset k = cursor[0]; k < end[0]; ++k) {
        const float value = field.values[k];
        sum += value * value;
    }

    const Offset first = planned[cell];
    Offset output = first;
    for (unsigned int word = 0; word < grid.words; ++word) {
        Offset mask = masks[word * grid.cells + cell];
        while (mask) {
            const unsigned int channel = word * 32 + __ffs(mask) - 1;
            mask &= mask - 1;
            float values[7]{};
            #pragma unroll
            for (int i = 0; i < 7; ++i)
                if (cursor[i] < end[i] && field.channels[cursor[i]] == channel)
                    values[i] = field.values[cursor[i]++];

            const float center = values[0];
            float laplacian = 0.0f;
            if (grid.nx > 1)
                laplacian += values[1] + values[2] - 2.0f * center;
            if (grid.ny > 1)
                laplacian += values[3] + values[4] - 2.0f * center;
            if (grid.nz > 1)
                laplacian += values[5] + values[6] - 2.0f * center;
            const float updated = explicit_euler_update(
                model, center, sum - center * center, laplacian * model.inverse_dx2);
            if (retained(updated, threshold)) {
                next.channels[output] = static_cast<Channel>(channel);
                next.values[output++] = updated;
            }
        }
    }
    next.offsets[cell] = first;
    next.lengths[cell] = output - first;
    if (cell == 0)
        next.offsets[grid.cells] = needed;
}

template <typename T>
void copy_to_host(T *host, const T *device, std::size_t elements) {
    if (elements)
        check(cudaMemcpy(host, device, elements * sizeof(T), cudaMemcpyDeviceToHost),
              "download sparse field");
}

template <typename Channel> struct HostRows {
    std::vector<Offset> offsets, lengths;
    std::vector<Channel> channels;
    std::vector<float> values;

    HostRows(const Buffers<Channel> &field, Offset cells) : offsets(cells + 1), lengths(cells) {
        copy_to_host(offsets.data(), field.offsets.get(), offsets.size());
        copy_to_host(lengths.data(), field.lengths.get(), lengths.size());
        channels.resize(offsets.back());
        values.resize(offsets.back());
        copy_to_host(channels.data(), field.channels.get(), channels.size());
        copy_to_host(values.data(), field.values.get(), values.size());
    }
};

Offset with_headroom(Offset needed, Offset limit, unsigned int percent) {
    const auto reserve = (static_cast<std::uint64_t>(needed) * percent + 99) / 100;
    return static_cast<Offset>(std::min<std::uint64_t>(limit, std::max<std::uint64_t>(1, reserve)));
}

std::size_t scan_workspace_bytes(Offset cells) {
    std::size_t size = 0;
    auto *unused = static_cast<Offset *>(nullptr);
    check(cub::DeviceScan::ExclusiveSum(nullptr, size, unused, unused, cells + 1),
          "size sparse prefix scan");
    return std::max<std::size_t>(size, 1);
}

void scan_counts(unsigned char *workspace, std::size_t size, const Offset *counts,
                 Offset *offsets, Offset cells) {
    check(cub::DeviceScan::ExclusiveSum(workspace, size, counts, offsets, cells + 1),
          "scan sparse row offsets");
}

std::size_t channel_bytes(int q) {
    if (q <= 256)
        return sizeof(std::uint8_t);
    if (q <= 65536)
        return sizeof(std::uint16_t);
    return sizeof(std::uint32_t);
}

struct ProbeLayout {
    std::size_t mask_bytes;
    std::size_t row_bytes;
    std::size_t scan_offset;
    std::size_t scan_bytes;

    explicit ProbeLayout(Grid grid)
        : mask_bytes(static_cast<std::size_t>(grid.words) * grid.cells * sizeof(Offset)),
          row_bytes((grid.cells + 1ull) * sizeof(Offset)),
          // CUB temporary storage starts at a CUDA-aligned address within the inactive buffer.
          scan_offset((mask_bytes + 2 * row_bytes + 255) / 256 * 256),
          scan_bytes(scan_workspace_bytes(grid.cells)) {}

    std::size_t bytes() const { return scan_offset + scan_bytes; }
};

std::size_t packed_storage(Offset cells, Offset capacity, std::size_t index_bytes) {
    return (2ull * cells + 1) * sizeof(Offset) + capacity * (sizeof(float) + index_bytes);
}

SparseProbe sparse_footprint(const Config &config, Grid grid, const ProbeLayout &layout,
                            Offset candidates, std::size_t extra_bytes) {
    const auto capacity = with_headroom(candidates, grid.values, 110);
    const auto packed = packed_storage(grid.cells, capacity, channel_bytes(grid.q));
    const auto workspace = layout.mask_bytes + 2 * layout.row_bytes + layout.scan_bytes + sizeof(BatchFailure);
    const auto snapshots = config.snapshot_interval > 0 ? SnapshotStatistics::required_bytes(config) : 0;
    const auto steady = workspace + snapshots + 2 * packed;
    return {static_cast<double>(candidates) / grid.values,
            static_cast<double>(steady) / (2ull * grid.values * sizeof(float)),
            capacity, extra_bytes, steady, workspace + packed};
}

template <typename Channel> class PackedEvolution final : public SparseEvolution {
  public:
    PackedEvolution(const Config &config, std::size_t budget)
        : config_(config),
          grid_(grid_for(config)),
          model_(model_parameters(config)), soa_(config.cuda_layout == CudaLayout::Soa),
          masks_(static_cast<std::size_t>(grid_.words) * grid_.cells),
          counts_(grid_.cells + 1), offsets_(grid_.cells + 1), failure_(1),
          workspace_(scan_workspace_bytes(grid_.cells)), budget_(budget) {
        check(cudaMemset(counts_.get() + grid_.cells, 0, sizeof(Offset)), "clear sparse count sentinel");
    }

    void convert(const float *dense, Offset capacity) override {
        initial_capacity_ = capacity;
        field_ = std::make_unique<Buffers<Channel>>(grid_.cells, capacity);
        // Once the inactive dense buffer has been released, build support in the sparse workspace.
        dense_support<<<blocks(grid_.cells), kernel_threads>>>(
            dense, grid_, soa_, config_.cuda_sparse.threshold, masks_.get(), counts_.get());
        check(cudaGetLastError(), "find retained amplitudes for sparse conversion");
        scan();
        pack_dense<<<blocks(grid_.cells), kernel_threads>>>(
            dense, grid_, soa_, masks_.get(), offsets_.get(), field_->view());
        check(cudaGetLastError(), "pack all cells into sparse storage");
        check(cudaDeviceSynchronize(), "finish dense-to-sparse conversion");
        peak_bytes_ = bytes();
    }

    void upload(const std::vector<float> &host, Offset capacity) override {
        initial_capacity_ = capacity;
        field_ = std::make_unique<Buffers<Channel>>(grid_.cells, capacity);
        std::vector<Offset> offsets(grid_.cells + 1), lengths(grid_.cells);
        std::vector<Channel> channels;
        std::vector<float> values;
        channels.reserve(capacity);
        values.reserve(capacity);
        for (Offset cell = 0; cell < grid_.cells; ++cell) {
            const auto first = values.size();
            offsets[cell] = static_cast<Offset>(first);
            for (int channel = 0; channel < grid_.q; ++channel) {
                const float value = host[cell * grid_.q + channel];
                if (retained(value, config_.cuda_sparse.threshold)) {
                    channels.push_back(static_cast<Channel>(channel));
                    values.push_back(value);
                }
            }
            lengths[cell] = static_cast<Offset>(values.size() - first);
        }
        if (values.size() > capacity)
            throw std::logic_error("packed host field exceeds the probed sparse capacity");
        offsets.back() = static_cast<Offset>(values.size());
        const auto copy = [](auto &target, const auto &source) {
            if (!source.empty())
                check(cudaMemcpy(target.get(), source.data(),
                    source.size() * sizeof(typename std::decay_t<decltype(source)>::value_type),
                    cudaMemcpyHostToDevice), "upload packed sparse field");
        };
        copy(field_->offsets, offsets);
        copy(field_->lengths, lengths);
        copy(field_->channels, channels);
        copy(field_->values, values);
        peak_bytes_ = bytes();
    }

    int advance(int steps) override {
        const int requested = steps;
        if (!next_ && !resize_next(initial_capacity_, initial_capacity_))
            return 0;
        while (steps > 0) {
            const int batch = std::min(steps, batch_steps);
            check(cudaMemset(failure_.get(), 0, failure_.bytes()), "clear sparse batch status");
            for (int step = 0; step < batch; ++step) {
                plan_sparse<<<blocks(grid_.cells), kernel_threads>>>(
                    field_->view(), grid_, masks_.get(), counts_.get(), failure_.get());
                check(cudaGetLastError(), "plan sparse evolution");
                scan();
                evolve_sparse<<<blocks(grid_.cells), kernel_threads>>>(field_->view(), next_->view(),
                    grid_, masks_.get(), offsets_.get(), model_, config_.cuda_sparse.threshold, failure_.get(), step);
                check(cudaGetLastError(), "evolve sparse field");
                field_.swap(next_);
            }
            BatchFailure failure;
            copy_to_host(&failure, failure_.get(), 1);
            if (!failure.required) {
                steps -= batch;
                continue;
            }

            // Failed and subsequent steps left both state buffers unchanged.
            if ((batch - failure.step) % 2)
                field_.swap(next_);
            steps -= failure.step;
            const auto grown = with_headroom(next_->capacity, grid_.values, 125);
            const auto needed = with_headroom(failure.required, grid_.values, 110);
            if (!resize_next(std::max(grown, needed), failure.required))
                break;
            ++growths_;
        }
        return requested - steps;
    }

    void download(std::vector<float> &host) const override {
        unpack(HostRows<Channel>(*field_, grid_.cells), host);
    }

    void snapshot(int step, std::vector<float> &host, const SnapshotCallback &callback) override {
        if (!statistics_) {
            statistics_.emplace(config_);
            peak_bytes_ = std::max(peak_bytes_, bytes());
        }

        const FieldView host_field = config_.snapshot_fields ? FieldView(host) : FieldView{};
        const auto data = statistics_->collect(SparseSnapshotRows<Channel>{field_->view()}, host_field);
        if (host_field)
            download(host);
        else
            compact_download_bytes_ += statistics_->download_bytes();
        callback(step, data);
    }

    std::size_t bytes() const override {
        return masks_.bytes() + counts_.bytes() + offsets_.bytes() + failure_.bytes() + workspace_.bytes() +
               (field_ ? field_->bytes() : 0) + (next_ ? next_->bytes() : 0) +
               (statistics_ ? SnapshotStatistics::required_bytes(config_) : 0);
    }

    std::size_t peak_bytes() const override { return peak_bytes_; }
    std::size_t growths() const override { return growths_; }
    std::size_t compact_download_bytes() const override { return compact_download_bytes_; }

  private:
    void scan() {
        scan_counts(workspace_.get(), workspace_.bytes(), counts_.get(), offsets_.get(), grid_.cells);
    }

    bool resize_next(Offset capacity, Offset required) {
        const auto inactive = next_ ? next_->bytes() : 0;
        const auto snapshot_reserve = !statistics_ && config_.snapshot_interval > 0 ?
                                      SnapshotStatistics::required_bytes(config_) : 0;
        const auto fixed = bytes() - inactive + snapshot_reserve +
                           packed_storage(grid_.cells, 0, sizeof(Channel));
        const auto maximum = fixed < budget_ ?
            std::min<std::size_t>(grid_.values, (budget_ - fixed) / (sizeof(Channel) + sizeof(float))) : 0;
        if (maximum < required)
            return false;
        next_.reset();
        next_ = std::make_unique<Buffers<Channel>>(grid_.cells, static_cast<Offset>(std::min<std::size_t>(capacity, maximum)));
        peak_bytes_ = std::max(peak_bytes_, bytes());
        return true;
    }

    void unpack(const HostRows<Channel> &rows, std::vector<float> &host) const {
        std::fill(host.begin(), host.end(), 0.0f);
        for (Offset cell = 0; cell < grid_.cells; ++cell) {
            const Offset first = rows.offsets[cell];
            for (Offset k = first; k < first + rows.lengths[cell]; ++k)
                host[cell * grid_.q + rows.channels[k]] = rows.values[k];
        }
    }

    const Config &config_;
    const Grid grid_;
    const ModelParameters model_;
    const bool soa_;
    DeviceBuffer<Offset> masks_, counts_, offsets_;
    DeviceBuffer<BatchFailure> failure_;
    DeviceBuffer<unsigned char> workspace_;
    const std::size_t budget_;
    Offset initial_capacity_ = 0;
    std::unique_ptr<Buffers<Channel>> field_, next_;
    std::optional<SnapshotStatistics> statistics_;
    std::size_t peak_bytes_ = 0, growths_ = 0, compact_download_bytes_ = 0;
};

} // namespace

std::optional<SparseProbe> probe_sparse(const Config &config, const float *dense,
                                       float *inactive, std::size_t inactive_bytes,
                                       std::size_t extra_budget) {
    const auto grid = grid_for(config);
    const ProbeLayout layout(grid);
    std::optional<DeviceBuffer<unsigned char>> owned;
    auto *scratch = reinterpret_cast<unsigned char *>(inactive);
    if (layout.bytes() > inactive_bytes) {
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "check memory available for sparse probe");
        if (layout.bytes() > std::min(free, extra_budget))
            return std::nullopt;
        owned.emplace(layout.bytes());
        scratch = owned->get();
    }

    auto *masks = reinterpret_cast<Offset *>(scratch);
    auto *counts = reinterpret_cast<Offset *>(scratch + layout.mask_bytes);
    auto *offsets = reinterpret_cast<Offset *>(scratch + layout.mask_bytes + layout.row_bytes);
    check(cudaMemset(counts + grid.cells, 0, sizeof(Offset)), "clear sparse probe sentinel");
    dense_support<<<blocks(grid.cells), kernel_threads>>>(dense, grid,
        config.cuda_layout == CudaLayout::Soa, config.cuda_sparse.threshold, masks, counts);
    check(cudaGetLastError(), "measure nonzero channels in dense field");
    count_dense_candidates<<<blocks(grid.cells), kernel_threads>>>(grid, masks, counts);
    check(cudaGetLastError(), "count dense stencil channels");
    scan_counts(scratch + layout.scan_offset, layout.scan_bytes, counts, offsets, grid.cells);

    Offset candidates;
    copy_to_host(&candidates, offsets + grid.cells, 1);
    return sparse_footprint(config, grid, layout, candidates, owned ? owned->bytes() : 0);
}

SparseProbe probe_sparse_host(const Config &config, const std::vector<float> &host) {
    const auto grid = grid_for(config);
    std::vector<Offset> masks(static_cast<std::size_t>(grid.cells) * grid.words, 0);
    for (Offset cell = 0; cell < grid.cells; ++cell)
        for (int channel = 0; channel < grid.q; ++channel)
            if (retained(host[cell * grid.q + channel], config.cuda_sparse.threshold))
                masks[static_cast<std::size_t>(cell) * grid.words + channel / 32] |= 1u << (channel % 32);

    Offset candidates = 0;
    for (Offset cell = 0; cell < grid.cells; ++cell) {
        Offset adjacent[7];
        neighbors(cell, grid, adjacent);
        for (unsigned int word = 0; word < grid.words; ++word) {
            Offset mask = 0;
            for (auto neighbor : adjacent)
                mask |= masks[static_cast<std::size_t>(neighbor) * grid.words + word];
            while (mask) {
                mask &= mask - 1;
                ++candidates;
            }
        }
    }
    return sparse_footprint(config, grid, ProbeLayout(grid), candidates, 0);
}

std::unique_ptr<SparseEvolution> make_sparse_evolution(const Config &config, std::size_t budget) {
    if (config.q <= 256)
        return std::make_unique<PackedEvolution<std::uint8_t>>(config, budget);
    if (config.q <= 65536)
        return std::make_unique<PackedEvolution<std::uint16_t>>(config, budget);
    return std::make_unique<PackedEvolution<std::uint32_t>>(config, budget);
}

} // namespace phasefield::cuda_detail
