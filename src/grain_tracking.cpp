#include "grain_tracking.hpp"
#include "phasefield/field_io.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace phasefield::tracking {
namespace {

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

int integer(std::string_view text) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0)
        throw std::runtime_error("invalid nonnegative integer: " + std::string(text));
    return value;
}

double number(const std::string &text) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value))
        throw std::runtime_error("invalid finite number: " + text);
    return value;
}

void strip_cr(std::string &line) {
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
}

std::filesystem::path snapshot_path(const std::filesystem::path &directory,
                                    const std::string &stem) {
    for (const char *extension : {".f32", ".pf16", ".i8"}) {
        const auto path = directory / (stem + extension);
        if (std::filesystem::is_regular_file(path))
            return path;
    }
    throw std::runtime_error("missing " + stem + " (.f32, .pf16, or .i8) in " + directory.string());
}

using Matches = std::vector<std::pair<std::size_t, int>>;

void order_matches(std::vector<Matches> &lists) {
    for (auto &matches : lists)
        std::sort(matches.begin(), matches.end(), [](const auto &a, const auto &b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
}

template <typename Lookup>
void write_ids(std::ostream &out, const Matches &matches, Lookup lookup) {
    const char *separator = "";
    for (const auto &[index, voxels] : matches) {
        (void)voxels;
        out << separator << lookup(index);
        separator = ";";
    }
}

} // namespace

SnapshotPayload load_snapshot(const std::filesystem::path &path, int nx, int ny, int nz, int q) {
    const auto cells = static_cast<std::size_t>(nx) * ny * nz;
    if (path.extension() == ".i8") {
        if (q > 128)
            throw std::invalid_argument("signed-byte input supports at most 128 channels");
        return read_binary<std::int8_t>(path, cells);
    }
    if (cells > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(q))
        throw std::invalid_argument("phase field size overflows");
    PhaseFieldReader reader(path);
    const std::array<std::uint32_t, 4> expected{static_cast<std::uint32_t>(nx),
        static_cast<std::uint32_t>(ny), static_cast<std::uint32_t>(nz),
        static_cast<std::uint32_t>(q)};
    const auto &shape = reader.shape();
    if (shape.values != cells * q || (shape.dimensions[0] && shape.dimensions != expected))
        throw std::runtime_error("phase field does not match grid: " + path.string());
    std::vector<float> values(shape.values);
    reader.read(values.data(), values.size());
    return values;
}

Run read_run(const std::filesystem::path &directory, std::optional<float> requested_min_eta) {
    std::ifstream summary(directory / "run_summary.txt");
    if (!summary)
        throw std::runtime_error("cannot read run_summary.txt");
    std::unordered_map<std::string, std::string> settings;
    std::string line;
    while (std::getline(summary, line)) {
        strip_cr(line);
        const auto split = line.find('=');
        if (split != std::string::npos)
            settings.emplace(line.substr(0, split), line.substr(split + 1));
    }
    for (const char *name : {"grid", "q", "dx", "dt", "steps"})
        if (!settings.count(name))
            throw std::runtime_error(std::string("run_summary.txt missing ") + name);
    const auto &grid = settings.at("grid");
    const auto first = grid.find('x'), second = grid.rfind('x');
    if (first == std::string::npos || second == first)
        throw std::runtime_error("expected grid=nx x ny x nz (without spaces)");
    Run run{integer(grid.substr(0, first)), integer(grid.substr(first + 1, second - first - 1)),
            integer(grid.substr(second + 1)), integer(settings.at("q")),
            number(settings.at("dx")), {}};
    const int steps = integer(settings.at("steps"));
    const double dt = number(settings.at("dt"));
    if (run.nx <= 0 || run.ny <= 0 || run.nz <= 0 || run.q <= 0 || run.dx <= 0 || dt <= 0)
        throw std::runtime_error("nonpositive grid or model parameters in run_summary.txt");
    if (const auto interval = settings.find("snapshot_interval");
            interval != settings.end() && integer(interval->second) == 0)
        throw std::runtime_error("enable snapshots in the solver to track grains");
    const auto full_fields = settings.find("snapshot_fields");
    const auto format = settings.find("field_output");
    const char *field_suffix = format != settings.end() && format->second != "fp32"
        ? ".pf16" : ".f32";
    const auto threshold = settings.find("orientation_min_eta");
    bool use_orientation_snapshots = false;
    if (threshold != settings.end()) {
        const float recorded = static_cast<float>(number(threshold->second));
        if (!std::isfinite(recorded) || recorded < 0.0f)
            throw std::runtime_error("invalid orientation_min_eta in run_summary.txt");
        run.min_eta = requested_min_eta.value_or(recorded);
        use_orientation_snapshots = run.min_eta == recorded;
        if (!use_orientation_snapshots &&
                (full_fields == settings.end() || full_fields->second != "true"))
            throw std::runtime_error("a different --min-eta requires full field snapshots");
    } else {
        if (full_fields != settings.end() && full_fields->second != "true")
            throw std::runtime_error("tracking requires full fields or orientation snapshots");
        run.min_eta = requested_min_eta.value_or(run.min_eta);
    }

    std::ifstream log(directory / "snapshots.csv");
    if (!std::getline(log, line))
        throw std::runtime_error("snapshots.csv is missing or empty; enable solver snapshots");
    strip_cr(line);
    if (line != "step,time,mean_phi")
        throw std::runtime_error("unexpected snapshots.csv header");
    while (std::getline(log, line)) {
        strip_cr(line);
        const auto a = line.find(',');
        const auto b = a == std::string::npos ? a : line.find(',', a + 1);
        if (b == std::string::npos)
            throw std::runtime_error("expected step,time,mean_phi in each snapshot row");
        const int step = integer(line.substr(0, a));
        const double time = number(line.substr(a + 1, b - a - 1));
        if (step > steps || time < 0 || (run.frames.empty() ? step != 0 :
                step <= run.frames.back().step || time <= run.frames.back().time))
            throw std::runtime_error("snapshot steps and times must increase, starting at step 0");
        std::ostringstream stem;
        stem << "snapshot_" << std::setw(8) << std::setfill('0') << step;
        const bool legacy = threshold == settings.end() && full_fields == settings.end();
        auto path = legacy ? snapshot_path(directory, stem.str()) :
            directory / (stem.str() + (use_orientation_snapshots ? ".i8" : field_suffix));
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("missing snapshot " + path.string());
        run.frames.push_back({step, time, std::move(path)});
    }
    if (run.frames.empty())
        throw std::runtime_error("snapshots.csv has no saved frames");
    if (run.frames.back().step < steps) {
        if (const auto final = settings.find("write_field");
                final != settings.end() && final->second == "false")
            throw std::runtime_error("the run did not save a final field or snapshot");
        const double time = steps * dt;
        if (!std::isfinite(time) || time <= run.frames.back().time)
            throw std::runtime_error("final time must be after the last snapshot");
        auto path = format == settings.end() ? snapshot_path(directory, "final_eta")
            : directory / (std::string("final_eta") + field_suffix);
        run.frames.push_back({steps, time, std::move(path)});
    }
    return run;
}

void write_parameters(const std::filesystem::path &directory, const Run &run,
                      int min_voxels, int min_overlap) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(directory / "tracking_parameters.txt");
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "grid=" << run.nx << 'x' << run.ny << 'x' << run.nz << '\n'
        << "q=" << run.q << '\n'
        << "dx=" << run.dx << '\n'
        << "min_eta=" << run.min_eta << '\n'
        << "min_voxels=" << min_voxels << '\n'
        << "min_overlap=" << min_overlap << '\n'
        << "connectivity=periodic 6-neighbor\n"
        << "frames=" << run.frames.size() << '\n';
    out.close();
}

Lineage::Lineage(const std::filesystem::path &directory, double dx)
    : grains_(directory / "grains.csv"), events_(directory / "events.csv"), dx_(dx) {
    grains_.exceptions(std::ios::failbit | std::ios::badbit);
    events_.exceptions(std::ios::failbit | std::ios::badbit);
    grains_ << "step,time,grain_id,orientation,voxels,volume,equivalent_radius,"
               "voxel_change,gained_voxels,lost_voxels\n" << std::setprecision(10);
    events_ << "step,previous_step,event,predecessor_ids,successor_ids\n";
}

void Lineage::advance(const Snapshot &frame, const std::vector<Component> &components,
                      const std::vector<Overlap> &overlaps, int min_overlap) {
    std::unordered_map<int, std::size_t> old_index, new_index;
    for (std::size_t i = 0; i < previous_.size(); ++i)
        old_index.emplace(previous_[i].label, i);
    for (std::size_t i = 0; i < components.size(); ++i)
        new_index.emplace(components[i].label, i);
    std::vector<Matches> parents(components.size()), children(previous_.size());
    for (const auto &overlap : overlaps) {
        if (overlap.voxels < min_overlap)
            continue;
        const auto old = old_index.at(overlap.previous_label);
        const auto now = new_index.at(overlap.current_label);
        parents[now].emplace_back(old, overlap.voxels);
        children[old].emplace_back(now, overlap.voxels);
    }
    order_matches(parents);
    order_matches(children);

    const auto old_id = [&](std::size_t i) { return ids_.at(previous_[i].label); };
    std::unordered_map<int, std::int64_t> current_ids;
    const auto new_id = [&](std::size_t i) { return current_ids.at(components[i].label); };
    const std::string before = previous_step_ < 0 ? "" : std::to_string(previous_step_);
    for (std::size_t now = 0; now < components.size(); ++now) {
        const auto &grain = components[now];
        const auto &matches = parents[now];
        const bool inherits = !matches.empty() && children[matches.front().first].front().first == now;
        const auto id = inherits ? old_id(matches.front().first) : next_id_++;
        current_ids.emplace(grain.label, id);

        if (matches.empty() || matches.size() > 1) {
            const char *event = matches.empty() ? (previous_step_ < 0 ? "initial" : "appearance") : "merge";
            events_ << frame.step << ',' << before << ',' << event << ',';
            write_ids(events_, matches, old_id);
            events_ << ',' << id << '\n';
        }
        const double volume = grain.voxels * dx_ * dx_ * dx_;
        static constexpr double pi = 3.14159265358979323846;
        grains_ << frame.step << ',' << frame.time << ',' << id << ',' << grain.orientation
                << ',' << grain.voxels << ',' << volume << ',' << std::cbrt(3 * volume / (4 * pi));
        if (inherits) {
            const auto [old, shared] = matches.front();
            const int old_count = previous_[old].voxels;
            grains_ << ',' << grain.voxels - old_count << ',' << grain.voxels - shared
                    << ',' << old_count - shared << '\n';
        } else {
            grains_ << ",,,\n";
        }
    }
    for (std::size_t old = 0; old < previous_.size(); ++old) {
        const auto &matches = children[old];
        if (matches.empty() || matches.size() > 1) {
            events_ << frame.step << ',' << before << ','
                    << (matches.empty() ? "disappearance" : "split") << ',' << old_id(old) << ',';
            write_ids(events_, matches, new_id);
            events_ << '\n';
        }
    }
    ids_.swap(current_ids);
    previous_ = components;
    previous_step_ = frame.step;
}

void Lineage::finish() {
    grains_.close();
    events_.close();
}

} // namespace phasefield::tracking
