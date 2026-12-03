#include "grain_gpu.cuh"

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace phasefield::grain_gpu {
using tracking::Component;
using tracking::Overlap;

namespace {
using cuda_detail::check;
using cuda_detail::Event;
constexpr unsigned int threads = 256;

__global__ void classify(const float *field, int *orientation, int *invalid, Grid grid,
                         float min_eta) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<unsigned int>(grid.cells))
        return;
    const float *values = field + static_cast<std::size_t>(index) * grid.q;
    int winner = 0;
    float largest = values[0];
    bool finite = isfinite(largest);
    for (int q = 1; q < grid.q; ++q) {
        const float value = values[q];
        finite &= isfinite(value);
        if (value > largest) {
            largest = value;
            winner = q;
        }
    }
    if (!finite)
        atomicExch(invalid, 1);
    orientation[index] = finite && largest >= min_eta ? winner : -1;
}

__global__ void decode_orientations(const std::int8_t *input, int *orientation,
                                    int *invalid, Grid grid) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<unsigned int>(grid.cells))
        return;
    const int tag = input[index];
    if (tag < -1 || tag >= grid.q)
        atomicExch(invalid, 1);
    orientation[index] = tag;
}

__global__ void initialize_parents(const int *orientation, int *parent, int cells) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<unsigned int>(cells))
        parent[index] = orientation[index] < 0 ? -1 : static_cast<int>(index);
}

__device__ int find_concurrent(int *parent, int i) {
    for (;;) {
        const int next = atomicAdd(parent + i, 0);
        if (i == next)
            return i;
        const int grandparent = atomicAdd(parent + next, 0);
        if (next != grandparent)
            atomicCAS(parent + i, next, grandparent);
        i = next;
    }
}

__device__ void join(int *parent, int a, int b) {
    for (;;) {
        a = find_concurrent(parent, a);
        b = find_concurrent(parent, b);
        if (a == b)
            return;
        const int high = a > b ? a : b;
        const int low = a > b ? b : a;
        // Hook only a root. Always pointing to a lower index prevents cycles.
        if (atomicCAS(parent + high, high, low) == high)
            return;
    }
}

__global__ void connect_faces(const int *orientation, int *parent, Grid grid) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned int>(grid.cells) || orientation[i] < 0)
        return;
    const int index = static_cast<int>(i);
    const int plane = grid.nx * grid.ny;
    const int x = index % grid.nx;
    const int y = (index / grid.nx) % grid.ny;
    const int z = index / plane;
    // Each positive axis represents both directions of an undirected edge.
    const int neighbor_x = x + 1 == grid.nx ? index - x : index + 1;
    const int neighbor_y = y + 1 == grid.ny ? index - y * grid.nx : index + grid.nx;
    const int neighbor_z = z + 1 == grid.nz ? index - z * plane : index + plane;
    if (neighbor_x != index && orientation[neighbor_x] == orientation[index])
        join(parent, index, neighbor_x);
    if (neighbor_y != index && orientation[neighbor_y] == orientation[index])
        join(parent, index, neighbor_y);
    if (neighbor_z != index && orientation[neighbor_z] == orientation[index])
        join(parent, index, neighbor_z);
}

__global__ void label_and_count(const int *parent, int *labels, int *sizes, int cells) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<unsigned int>(cells))
        return;
    int root = parent[index];
    if (root < 0) {
        labels[index] = 0;
        return;
    }
    // The union pass is complete and the parent forest is now read-only.
    while (parent[root] != root)
        root = parent[root];
    labels[index] = root + 1;
    atomicAdd(sizes + root, 1);
}

__global__ void filter_labels(int *labels, const int *sizes, int cells, int min_voxels) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<unsigned int>(cells)) {
        const int label = labels[index];
        if (label > 0 && sizes[label - 1] < min_voxels)
            labels[index] = 0;
    }
}

struct Retained {
    int min_voxels;
    __host__ __device__ bool operator()(int size) const { return size >= min_voxels; }
};

__global__ void collect_components(const int *sizes, const int *orientation, int cells,
                                   int min_voxels, Component *components, int *count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<unsigned int>(cells) && sizes[index] >= min_voxels) {
        const int slot = atomicAdd(count, 1);
        components[slot] = {static_cast<int>(index) + 1, orientation[index], sizes[index]};
    }
}

__global__ void overlap_keys(const int *previous_labels, const int *current_labels,
                             const int *previous_orientation, const int *current_orientation,
                             std::uint64_t *keys, int cells) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<unsigned int>(cells))
        return;
    const auto old = static_cast<std::uint64_t>(previous_labels[index]);
    const auto now = static_cast<std::uint64_t>(current_labels[index]);
    keys[index] = old && now && previous_orientation[index] == current_orientation[index]
                      ? (old << 32) | now : 0;
}

__global__ void extract_slice(const int *labels, Slice slice, int *section) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned int>(slice.width * slice.height))
        return;
    const auto column = i % slice.width;
    const auto row = i / slice.width;
    section[i] = labels[slice.offset + column * slice.column_stride + row * slice.row_stride];
}

template <typename T>
std::vector<T> read_binary(const std::filesystem::path &path, std::size_t elements) {
    if (elements > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) /
                       sizeof(T))
        throw std::runtime_error("input is too large");
    const auto bytes = static_cast<std::streamsize>(elements * sizeof(T));
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != bytes)
        throw std::runtime_error("cannot read grid from " + path.string() + " (wrong file size or missing)");
    std::vector<T> data(elements);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error("failed reading " + path.string());
    return data;
}

template <typename T>
void upload(DeviceBuffer<T> &device, const std::vector<T> &host) {
    check(cudaMemcpy(device.get(), host.data(), device.bytes(), cudaMemcpyHostToDevice),
          "copy snapshot to GPU");
}

float elapsed(const Event &start, const Event &stop) {
    check(cudaEventSynchronize(stop.get()), "wait for analysis");
    float ms;
    check(cudaEventElapsedTime(&ms, start.get(), stop.get()), "measure analysis");
    return ms;
}

unsigned int blocks_for(Grid grid) {
    return (static_cast<unsigned int>(grid.cells) + threads - 1) / threads;
}

} // namespace

float classify_frame(const std::filesystem::path &path, Grid grid, float min_eta,
                     DeviceBuffer<int> &orientation) {
    const auto cells = static_cast<std::size_t>(grid.cells);
    const auto blocks = blocks_for(grid);
    DeviceBuffer<int> invalid(1);
    check(cudaMemset(invalid.get(), 0, invalid.bytes()), "clear invalid-input flag");
    Event start, stop;
    const bool preclassified = path.extension() == ".i8";
    float classify_ms;
    if (preclassified) {
        if (grid.q > 128)
            throw std::invalid_argument("signed-byte input supports at most 128 channels");
        const auto host = read_binary<std::int8_t>(path, cells);
        DeviceBuffer<std::int8_t> device(cells);
        upload(device, host);
        check(cudaEventRecord(start.get()), "start orientation decode");
        decode_orientations<<<blocks, threads>>>(device.get(), orientation.get(), invalid.get(), grid);
        check(cudaGetLastError(), "decode orientations");
        check(cudaEventRecord(stop.get()), "finish orientation decode");
        classify_ms = elapsed(start, stop);
    } else {
        if (cells > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(grid.q))
            throw std::invalid_argument("phase field size overflows");
        const auto values = cells * grid.q;
        const auto host = read_binary<float>(path, values);
        DeviceBuffer<float> field(values);
        upload(field, host);
        check(cudaEventRecord(start.get()), "start phase field classification");
        classify<<<blocks, threads>>>(field.get(), orientation.get(), invalid.get(), grid, min_eta);
        check(cudaGetLastError(), "classify phase field");
        check(cudaEventRecord(stop.get()), "finish phase field classification");
        classify_ms = elapsed(start, stop);
    }
    int has_invalid = 0;
    check(cudaMemcpy(&has_invalid, invalid.get(), sizeof(int), cudaMemcpyDeviceToHost),
          "read invalid-input flag");
    if (has_invalid)
        throw std::runtime_error("input has a non-finite eta or invalid orientation label");
    return classify_ms;
}

float segment_frame(Grid grid, int min_voxels, const DeviceBuffer<int> &orientation,
                    DeviceBuffer<int> &parent, DeviceBuffer<int> &sizes, DeviceBuffer<int> &labels) {
    const auto blocks = blocks_for(grid);
    Event start, stop;
    check(cudaEventRecord(start.get()), "start connected components");
    check(cudaMemset(sizes.get(), 0, sizes.bytes()), "clear component sizes");
    initialize_parents<<<blocks, threads>>>(orientation.get(), parent.get(), grid.cells);
    check(cudaGetLastError(), "initialize grain parents");
    connect_faces<<<blocks, threads>>>(orientation.get(), parent.get(), grid);
    check(cudaGetLastError(), "connect periodic grain faces");
    label_and_count<<<blocks, threads>>>(parent.get(), labels.get(), sizes.get(), grid.cells);
    check(cudaGetLastError(), "count grain sizes");
    filter_labels<<<blocks, threads>>>(labels.get(), sizes.get(), grid.cells, min_voxels);
    check(cudaGetLastError(), "filter grain labels");
    check(cudaEventRecord(stop.get()), "finish connected components");
    return elapsed(start, stop);
}

std::vector<Component> components_for(Grid grid, int min_voxels,
                                      const DeviceBuffer<int> &orientation,
                                      const DeviceBuffer<int> &sizes) {
    const auto first = thrust::device_pointer_cast(sizes.get());
    const auto n = thrust::count_if(first, first + grid.cells, Retained{min_voxels});
    std::vector<Component> result(static_cast<std::size_t>(n));
    if (result.empty())
        return result;
    DeviceBuffer<Component> components(result.size());
    DeviceBuffer<int> count(1);
    check(cudaMemset(count.get(), 0, count.bytes()), "clear component counter");
    collect_components<<<blocks_for(grid), threads>>>(sizes.get(), orientation.get(),
        grid.cells, min_voxels, components.get(), count.get());
    check(cudaGetLastError(), "collect component statistics");
    download(result, components);
    std::sort(result.begin(), result.end(), [](const Component &a, const Component &b) {
        return a.orientation != b.orientation ? a.orientation < b.orientation : a.label < b.label;
    });
    return result;
}

OverlapCounter::OverlapCounter(Grid grid)
    : grid_(grid), keys_(grid.cells), distinct_(grid.cells), totals_(grid.cells) {}

std::vector<Overlap> OverlapCounter::between(const DeviceBuffer<int> &old_labels,
                             const DeviceBuffer<int> &new_labels,
                             const DeviceBuffer<int> &old_orientation,
                             const DeviceBuffer<int> &new_orientation,
                             std::size_t max_overlap_voxels) {
    if (max_overlap_voxels == 0)
        return {};
    overlap_keys<<<blocks_for(grid_), threads>>>(old_labels.get(), new_labels.get(),
        old_orientation.get(), new_orientation.get(), keys_.get(), grid_.cells);
    check(cudaGetLastError(), "form overlap pairs");
    auto first = thrust::device_pointer_cast(keys_.get());
    auto distinct = thrust::device_pointer_cast(distinct_.get());
    auto totals = thrust::device_pointer_cast(totals_.get());
    auto last = first + grid_.cells;
    // Compaction pays off for sparse frames. The smaller retained volume
    // bounds the number of possible nonzero overlap keys.
    constexpr std::size_t sparse_divisor = 5;
    if (max_overlap_voxels <= static_cast<std::size_t>(grid_.cells) / sparse_divisor)
        last = thrust::remove(first, last, std::uint64_t{0});
    if (last == first)
        return {};
    thrust::sort(first, last);
    // An encoded pair groups every voxel shared by the same two components.
    auto ends = thrust::reduce_by_key(first, last,
        thrust::make_constant_iterator(1), distinct, totals);
    const auto n = static_cast<std::size_t>(ends.first - distinct);
    std::vector<std::uint64_t> keys(n);
    std::vector<int> counts(n);
    download(keys, distinct_);
    download(counts, totals_);
    std::vector<Overlap> result;
    for (std::size_t i = !keys.empty() && keys.front() == 0 ? 1 : 0; i < n; ++i)
        result.push_back({static_cast<int>(keys[i] >> 32),
                          static_cast<int>(keys[i] & 0xffffffffu), counts[i]});
    return result;
}

void download_slice(const DeviceBuffer<int> &labels, Slice slice, DeviceBuffer<int> &scratch,
                    std::vector<int> &host) {
    host.resize(static_cast<std::size_t>(slice.width) * slice.height);
    const auto blocks = (static_cast<unsigned int>(host.size()) + threads - 1) / threads;
    extract_slice<<<blocks, threads>>>(labels.get(), slice, scratch.get());
    check(cudaGetLastError(), "extract grain slice");
    download(host, scratch);
}

} // namespace phasefield::grain_gpu
