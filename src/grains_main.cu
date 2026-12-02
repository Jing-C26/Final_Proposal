#include "cuda_support.cuh"
#include "grain_tracking.hpp"

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/sort.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using phasefield::cuda_detail::check;
using phasefield::cuda_detail::DeviceBuffer;
using phasefield::cuda_detail::Event;
using phasefield::tracking::Component;
using phasefield::tracking::Overlap;
constexpr unsigned int threads = 256;

struct Grid {
    int nx;
    int ny;
    int nz;
    int q;
    int cells;
};

struct Slice {
    int width, height;
    int offset, column_stride, row_stride;
};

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

int nonnegative_int(std::string_view text) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return value;
}

int positive_int(std::string_view text) {
    const int value = nonnegative_int(text);
    if (value == 0)
        throw std::invalid_argument("expected a positive integer");
    return value;
}

struct SliceRequest {
    std::string name;
    Slice geometry;
};

SliceRequest parse_slice(std::string_view text, Grid grid) {
    if (text.size() < 4 || text[2] != ':')
        throw std::invalid_argument("expected --export-slice xy:INDEX, xz:INDEX, or yz:INDEX");
    const auto plane = text.substr(0, 2);
    const int index = nonnegative_int(text.substr(3));
    const auto name = std::string(plane) + "_" + std::to_string(index);
    const int layer = grid.nx * grid.ny;
    if (plane == "xy" && index < grid.nz)
        return {name, {grid.nx, grid.ny, index * layer, 1, grid.nx}};
    if (plane == "xz" && index < grid.ny)
        return {name, {grid.nx, grid.nz, index * grid.nx, 1, layer}};
    if (plane == "yz" && index < grid.nx)
        return {name, {grid.ny, grid.nz, index, grid.nx, layer}};
    throw std::invalid_argument("invalid slice plane or index outside the grid");
}

Grid make_grid(int nx, int ny, int nz, int q) {
    Grid grid{nx, ny, nz, q, 0};
    const auto cap = std::numeric_limits<int>::max();
    if (grid.nx > cap / grid.ny || grid.nx * grid.ny > cap / grid.nz)
        throw std::invalid_argument("grid is too large for 32-bit labels");
    grid.cells = grid.nx * grid.ny * grid.nz;
    return grid;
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
void write_labels(const std::filesystem::path &path, const std::vector<T> &labels) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(labels.data()),
               static_cast<std::streamsize>(labels.size() * sizeof(T)));
    file.close();
}

template <typename T>
void upload(DeviceBuffer<T> &device, const std::vector<T> &host) {
    check(cudaMemcpy(device.get(), host.data(), device.bytes(), cudaMemcpyHostToDevice),
          "copy snapshot to GPU");
}

template <typename T>
void download(std::vector<T> &host, const DeviceBuffer<T> &device) {
    if (!host.empty())
        check(cudaMemcpy(host.data(), device.get(), host.size() * sizeof(T), cudaMemcpyDeviceToHost),
              "copy result to host");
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

class OverlapCounter {
  public:
    explicit OverlapCounter(Grid grid)
        : grid_(grid), keys_(grid.cells), distinct_(grid.cells), totals_(grid.cells) {}

    std::vector<Overlap> between(const DeviceBuffer<int> &old_labels,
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

  private:
    Grid grid_;
    DeviceBuffer<std::uint64_t> keys_, distinct_;
    DeviceBuffer<int> totals_;
};

void analyze(const std::filesystem::path &path, Grid grid, const std::string &prefix,
             float min_eta, int min_voxels) {
    static_assert(sizeof(int) == 4, "raw labels require 32-bit int");
    const auto cells = static_cast<std::size_t>(grid.cells);
    DeviceBuffer<int> orientation(cells), parent(cells), labels(cells), sizes(cells);
    const float classify_ms = classify_frame(path, grid, min_eta, orientation);
    const float components_ms = segment_frame(grid, min_voxels, orientation, parent, sizes, labels);
    auto components = components_for(grid, min_voxels, orientation, sizes);
    std::sort(components.begin(), components.end(), [](const Component &a, const Component &b) {
        return a.label < b.label;
    });
    std::vector<int> host_labels(cells);
    download(host_labels, labels);
    write_labels(prefix + "_labels.i32", host_labels);
    std::ofstream table(prefix + "_grains.csv");
    table << "label,orientation,voxels\n";
    for (const auto &component : components)
        table << component.label << ',' << component.orientation << ',' << component.voxels << '\n';
    table.close();
    if (!table)
        throw std::runtime_error("failed writing " + prefix + "_grains.csv");
    std::cout << std::setprecision(8) << "grains=" << components.size() << '\n'
              << "classify_ms=" << classify_ms << '\n'
              << "components_ms=" << components_ms << '\n';
}

float eta_threshold(const std::string &text) {
    std::size_t parsed = 0;
    const float value = std::stof(text, &parsed);
    if (parsed != text.size() || !std::isfinite(value) || value < 0)
        throw std::invalid_argument("min_eta must be nonnegative and finite");
    return value;
}

std::set<int> selected_steps(std::string_view list) {
    std::set<int> result;
    for (;;) {
        const auto comma = list.find(',');
        result.insert(nonnegative_int(list.substr(0, comma)));
        if (comma == std::string_view::npos)
            return result;
        list.remove_prefix(comma + 1);
    }
}

void write_persistent_ids(const std::filesystem::path &directory, std::string_view prefix,
                          int step, const std::vector<int> &local,
                          const phasefield::tracking::Lineage &tracker) {
    std::vector<std::int64_t> ids(local.size());
    for (std::size_t i = 0; i < local.size(); ++i)
        if (local[i] != 0)
            ids[i] = tracker.ids().at(local[i]);
    std::ostringstream name;
    name << prefix << std::setw(8) << std::setfill('0') << step << ".i64";
    write_labels(directory / name.str(), ids);
}

class SliceWriter {
  public:
    SliceWriter(const std::filesystem::path &directory, Slice geometry)
        : directory_(directory), geometry_(geometry) {
        std::filesystem::create_directories(directory_);
        frames_.exceptions(std::ios::badbit | std::ios::failbit);
        frames_.open(directory_ / "slice_frames.csv");
        frames_ << "step,time,width,height\n" << std::setprecision(10);
    }

    void write(const phasefield::tracking::Snapshot &frame, const DeviceBuffer<int> &labels,
               const phasefield::tracking::Lineage &tracker, DeviceBuffer<int> &device,
               std::vector<int> &host) {
        host.resize(static_cast<std::size_t>(geometry_.width) * geometry_.height);
        const auto blocks = (static_cast<unsigned int>(host.size()) + threads - 1) / threads;
        extract_slice<<<blocks, threads>>>(labels.get(), geometry_, device.get());
        check(cudaGetLastError(), "extract crystal slice");
        download(host, device);
        write_persistent_ids(directory_, "slice_ids_", frame.step, host, tracker);
        frames_ << frame.step << ',' << frame.time << ',' << geometry_.width << ','
                << geometry_.height << '\n';
    }

    void finish() { frames_.close(); }

  private:
    std::filesystem::path directory_;
    Slice geometry_;
    std::ofstream frames_;
};

void track_run(int argc, char **argv) {
    if (argc < 4)
        throw std::invalid_argument("Usage: phasefield_grains track run_dir output_dir [options]");
    const std::filesystem::path directory(argv[2]), output(argv[3]);
    std::optional<float> min_eta;
    int min_voxels = 8, min_overlap = 1;
    std::set<int> exports;
    bool export_all = false;
    std::vector<std::string_view> slice_specs;
    for (int i = 4; i < argc; i += 2) {
        if (i + 1 >= argc)
            throw std::invalid_argument("missing value for " + std::string(argv[i]));
        const std::string_view option(argv[i]);
        if (option == "--min-eta")
            min_eta = eta_threshold(argv[i + 1]);
        else if (option == "--min-voxels")
            min_voxels = positive_int(argv[i + 1]);
        else if (option == "--min-overlap")
            min_overlap = positive_int(argv[i + 1]);
        else if (option == "--export-steps") {
            const std::string_view selection(argv[i + 1]);
            export_all = selection == "all";
            exports = export_all ? std::set<int>{} : selected_steps(selection);
        }
        else if (option == "--export-slice")
            slice_specs.emplace_back(argv[i + 1]);
        else
            throw std::invalid_argument("unknown option " + std::string(option));
    }
    const auto run = phasefield::tracking::read_run(directory, min_eta);
    for (int step : exports)
        if (std::none_of(run.frames.begin(), run.frames.end(),
                         [step](const auto &frame) { return frame.step == step; }))
            throw std::invalid_argument("requested export is not a saved step: " + std::to_string(step));
    const Grid grid = make_grid(run.nx, run.ny, run.nz, run.q);
    const auto cells = static_cast<std::size_t>(grid.cells);
    std::vector<SliceRequest> slices;
    std::set<std::string> slice_names;
    for (const auto spec : slice_specs) {
        auto request = parse_slice(spec, grid);
        if (!slice_names.insert(request.name).second)
            throw std::invalid_argument("duplicate slice " + request.name);
        slices.push_back(std::move(request));
    }
    if (std::filesystem::exists(output))
        throw std::runtime_error("tracking output directory already exists");
    auto staging = output;
    staging += ".partial";
    if (!std::filesystem::create_directory(staging))
        throw std::runtime_error("tracking staging directory already exists");
    phasefield::tracking::Lineage tracker(staging, run.dx);
    DeviceBuffer<int> old_labels(cells), new_labels(cells), old_orientation(cells),
                      new_orientation(cells), parent(cells), sizes(cells);
    OverlapCounter overlaps(grid);
    std::vector<int> host_volume;
    if (export_all || !exports.empty())
        host_volume.resize(cells);
    std::ofstream volume_frames;
    if (export_all) {
        volume_frames.exceptions(std::ios::badbit | std::ios::failbit);
        volume_frames.open(staging / "volume_frames.csv");
        volume_frames << "step,time,nx,ny,nz\n" << std::setprecision(10);
    }
    std::optional<DeviceBuffer<int>> device_slice;
    std::vector<int> host_slice;
    std::vector<SliceWriter> slice_writers;
    slice_writers.reserve(slices.size());
    std::size_t max_slice_size = 0;
    for (const auto &slice : slices) {
        slice_writers.emplace_back(slices.size() == 1 ? staging : staging / slice.name,
                                   slice.geometry);
        const auto size = static_cast<std::size_t>(slice.geometry.width) * slice.geometry.height;
        max_slice_size = std::max(max_slice_size, size);
    }
    if (max_slice_size) {
        device_slice.emplace(max_slice_size);
        host_slice.reserve(max_slice_size);
    }
    std::size_t previous_voxels = 0;
    for (const auto &frame : run.frames) {
        classify_frame(frame.path, grid, run.min_eta, new_orientation);
        segment_frame(grid, min_voxels, new_orientation, parent, sizes, new_labels);
        const auto components = components_for(grid, min_voxels, new_orientation, sizes);
        const auto current_voxels = std::accumulate(components.begin(), components.end(),
            std::size_t{0}, [](std::size_t total, const Component &component) {
                return total + component.voxels;
            });
        tracker.advance(frame, components,
            overlaps.between(old_labels, new_labels, old_orientation, new_orientation,
                             std::min(previous_voxels, current_voxels)), min_overlap);
        if (export_all || exports.count(frame.step)) {
            download(host_volume, new_labels);
            write_persistent_ids(staging, "grain_ids_", frame.step, host_volume, tracker);
        }
        if (export_all)
            volume_frames << frame.step << ',' << frame.time << ',' << grid.nx << ','
                          << grid.ny << ',' << grid.nz << '\n';
        for (auto &writer : slice_writers)
            writer.write(frame, new_labels, tracker, *device_slice, host_slice);
        old_labels.swap(new_labels);
        old_orientation.swap(new_orientation);
        previous_voxels = current_voxels;
    }
    tracker.finish();
    if (export_all)
        volume_frames.close();
    for (auto &writer : slice_writers)
        writer.finish();
    std::filesystem::rename(staging, output);
    std::cout << "Tracked " << run.frames.size() << " saved frames in " << output.string() << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "track") {
            track_run(argc, argv);
            return 0;
        }
        if (argc < 7 || argc > 9)
            throw std::invalid_argument(
                "Usage: phasefield_grains <snapshot.f32|orientations.i8> nx ny nz q "
                "output_prefix [min_eta=0.5] [min_voxels=8]");
        const float min_eta = argc > 7 ? eta_threshold(argv[7]) : 0.5f;
        const int min_voxels = argc == 9 ? positive_int(argv[8]) : 8;
        analyze(argv[1], make_grid(positive_int(argv[2]), positive_int(argv[3]),
                                   positive_int(argv[4]), positive_int(argv[5])),
                argv[6], min_eta, min_voxels);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Grain analysis failed: " << error.what() << '\n';
        return 1;
    }
}
