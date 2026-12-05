#include "grain_output.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace phasefield::grain_gpu;
using phasefield::tracking::Component;
using phasefield::tracking::SliceRequest;
using phasefield::tracking::TrackingOutput;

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

void analyze(const std::filesystem::path &path, Grid grid, const std::string &prefix,
             float min_eta, int min_voxels) {
    const auto cells = static_cast<std::size_t>(grid.cells);
    DeviceBuffer<int> orientation(cells), parent(cells), labels(cells), sizes(cells);
    const float classify_ms = classify_frame(phasefield::tracking::load_snapshot(path, grid.nx, grid.ny, grid.nz, grid.q),
                                             grid, min_eta, orientation);
    const float components_ms = segment_frame(grid, min_voxels, orientation, parent, sizes, labels);
    auto components = components_for(grid, min_voxels, orientation, sizes);
    const auto count = components.size();
    phasefield::tracking::write_single_frame(prefix, std::move(components), labels, cells);
    std::cout << std::setprecision(8) << "grains=" << count << '\n'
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

struct TrackOptions {
    std::filesystem::path input, output;
    std::optional<float> min_eta;
    int min_voxels = 8;
    int min_overlap = 1;
    std::set<int> export_steps;
    bool export_all = false;
    std::vector<std::string> slice_specs;
};

TrackOptions parse_track_options(int argc, char **argv) {
    if (argc < 4)
        throw std::invalid_argument("Usage: phasefield_grains track run_dir output_dir [options]");
    TrackOptions options;
    options.input = argv[2];
    options.output = argv[3];
    for (int i = 4; i < argc; i += 2) {
        if (i + 1 >= argc)
            throw std::invalid_argument("missing value for " + std::string(argv[i]));
        const std::string_view option(argv[i]);
        if (option == "--min-eta")
            options.min_eta = eta_threshold(argv[i + 1]);
        else if (option == "--min-voxels")
            options.min_voxels = positive_int(argv[i + 1]);
        else if (option == "--min-overlap")
            options.min_overlap = positive_int(argv[i + 1]);
        else if (option == "--export-steps") {
            const std::string_view selection(argv[i + 1]);
            options.export_all = selection == "all";
            options.export_steps = options.export_all ? std::set<int>{} : selected_steps(selection);
        } else if (option == "--export-slice")
            options.slice_specs.emplace_back(argv[i + 1]);
        else
            throw std::invalid_argument("unknown option " + std::string(option));
    }
    return options;
}

std::vector<SliceRequest> parse_slices(const std::vector<std::string> &specs, Grid grid) {
    std::vector<SliceRequest> slices;
    std::set<std::string> slice_names;
    for (const auto &spec : specs) {
        auto request = parse_slice(spec, grid);
        if (!slice_names.insert(request.name).second)
            throw std::invalid_argument("duplicate slice " + request.name);
        slices.push_back(std::move(request));
    }
    return slices;
}

void track_run(const TrackOptions &options) {
    const auto run = phasefield::tracking::read_run(options.input, options.min_eta);
    for (int step : options.export_steps)
        if (std::none_of(run.frames.begin(), run.frames.end(),
                         [step](const auto &frame) { return frame.step == step; }))
            throw std::invalid_argument("requested export is not a saved step: " + std::to_string(step));
    const Grid grid = make_grid(run.nx, run.ny, run.nz, run.q);
    const auto slices = parse_slices(options.slice_specs, grid);
    phasefield::tracking::Lineage tracker;
    TrackingOutput output(options.output, run, options.min_voxels, options.min_overlap,
                          options.export_all, options.export_steps, slices);

    const auto cells = static_cast<std::size_t>(grid.cells);
    LabeledFrame previous(cells), current(cells);
    DeviceBuffer<int> parent(cells), sizes(cells);
    OverlapCounter overlaps(grid);
    for (const auto &frame : run.frames) {
        classify_frame(phasefield::tracking::load_snapshot(frame.path, grid.nx, grid.ny, grid.nz, grid.q),
                       grid, run.min_eta, current.orientations);
        segment_frame(grid, options.min_voxels, current.orientations, parent, sizes, current.labels);
        const auto components = components_for(grid, options.min_voxels, current.orientations, sizes);
        current.voxel_count = std::accumulate(components.begin(), components.end(),
            std::size_t{0}, [](std::size_t total, const Component &component) {
                return total + component.voxels;
            });
        const auto report = tracker.advance(frame.step, components, overlaps.between(previous, current),
                                            options.min_overlap);
        output.write(frame, report, tracker.ids(), current.labels);
        previous.swap(current);
    }
    output.finish();
    std::cout << "Tracked " << run.frames.size() << " saved frames in " << options.output.string() << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "track") {
            track_run(parse_track_options(argc, argv));
            return 0;
        }
        if (argc < 7 || argc > 9)
            throw std::invalid_argument(
                "Usage: phasefield_grains <snapshot.f32|snapshot.pf16|orientations.i8> nx ny nz q "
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
