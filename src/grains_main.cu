#include "grain_gpu.cuh"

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
using namespace phasefield::grain_gpu;
using phasefield::tracking::Component;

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
void write_labels(const std::filesystem::path &path, const std::vector<T> &labels) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(labels.data()),
               static_cast<std::streamsize>(labels.size() * sizeof(T)));
    file.close();
}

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
        download_slice(labels, geometry_, device, host);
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
    phasefield::tracking::write_parameters(staging, run, min_voxels, min_overlap);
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
