#include "grain_tracking.hpp"
#include "phasefield/field_io.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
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

} // namespace phasefield::tracking
