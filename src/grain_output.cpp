#include "grain_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace phasefield::tracking {
namespace {

std::filesystem::path prepare_staging(const std::filesystem::path &target) {
    if (std::filesystem::exists(target))
        throw std::runtime_error("tracking output directory already exists");
    auto staging = target;
    staging += ".partial";
    if (!std::filesystem::create_directory(staging))
        throw std::runtime_error("tracking staging directory already exists");
    return staging;
}

void open_table(std::ofstream &table, const std::filesystem::path &path, std::string_view header) {
    table.exceptions(std::ios::badbit | std::ios::failbit);
    table.open(path);
    table << header << '\n';
}

template <typename T>
void write_labels(const std::filesystem::path &path, const std::vector<T> &labels) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(labels.data()),
               static_cast<std::streamsize>(labels.size() * sizeof(T)));
    file.close();
}

void write_persistent_ids(const std::filesystem::path &directory, std::string_view prefix,
                          int step, const std::vector<int> &local, const GrainIds &ids) {
    std::vector<std::int64_t> persistent(local.size());
    for (std::size_t i = 0; i < local.size(); ++i)
        if (local[i] != 0)
            persistent[i] = ids.at(local[i]);

    std::ostringstream name;
    name << prefix << std::setw(8) << std::setfill('0') << step << ".i64";
    write_labels(directory / name.str(), persistent);
}

std::string_view event_name(EventKind kind) {
    switch (kind) {
    case EventKind::Initial: return "initial";
    case EventKind::Appearance: return "appearance";
    case EventKind::Merge: return "merge";
    case EventKind::Disappearance: return "disappearance";
    case EventKind::Split: return "split";
    }
    throw std::logic_error("unknown grain event");
}

void write_ids(std::ostream &stream, const std::vector<std::int64_t> &ids) {
    const char *separator = "";
    for (const auto id : ids) {
        stream << separator << id;
        separator = ";";
    }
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

} // namespace

void write_single_frame(const std::string &prefix, std::vector<Component> components,
                        const grain_gpu::DeviceBuffer<int> &labels, std::size_t cells) {
    static_assert(sizeof(int) == 4, "raw labels require 32-bit int");
    std::sort(components.begin(), components.end(), [](const Component &a, const Component &b) {
        return a.label < b.label;
    });
    std::vector<int> local(cells);
    grain_gpu::download(local, labels);
    write_labels(prefix + "_labels.i32", local);

    std::ofstream table;
    open_table(table, prefix + "_grains.csv", "label,orientation,voxels");
    for (const auto &component : components)
        table << component.label << ',' << component.orientation << ',' << component.voxels << '\n';
    table.close();
}

TrackingOutput::SliceOutput::SliceOutput(const std::filesystem::path &output, grain_gpu::Slice slice)
    : directory(output), geometry(slice) {
    std::filesystem::create_directories(directory);
    open_table(frames, directory / "slice_frames.csv", "step,time,width,height");
    frames << std::setprecision(10);
}

TrackingOutput::TrackingOutput(const std::filesystem::path &directory, const Run &run,
                               int min_voxels, int min_overlap, bool export_all,
                               const std::set<int> &export_steps, const std::vector<SliceRequest> &slices)
    : directory_(directory), staging_(prepare_staging(directory)), nx_(run.nx), ny_(run.ny), nz_(run.nz),
      dx_(run.dx), export_all_(export_all), export_steps_(export_steps) {
    open_table(grains_, staging_ / "grains.csv",
               "step,time,grain_id,orientation,voxels,volume,equivalent_radius,voxel_change,gained_voxels,lost_voxels");
    grains_ << std::setprecision(10);
    open_table(events_, staging_ / "events.csv", "step,previous_step,event,predecessor_ids,successor_ids");
    write_parameters(staging_, run, min_voxels, min_overlap);

    if (export_all_ || !export_steps_.empty())
        host_volume_.resize(static_cast<std::size_t>(nx_) * ny_ * nz_);
    if (export_all_) {
        open_table(volume_frames_, staging_ / "volume_frames.csv", "step,time,nx,ny,nz");
        volume_frames_ << std::setprecision(10);
    }

    std::size_t max_slice_size = 0;
    slices_.reserve(slices.size());
    for (const auto &slice : slices) {
        const auto target = slices.size() == 1 ? staging_ : staging_ / slice.name;
        slices_.emplace_back(target, slice.geometry);
        const auto size = static_cast<std::size_t>(slice.geometry.width) * slice.geometry.height;
        max_slice_size = std::max(max_slice_size, size);
    }
    if (max_slice_size > 0) {
        device_slice_.emplace(max_slice_size);
        host_slice_.reserve(max_slice_size);
    }
}

void TrackingOutput::write_lineage(const Snapshot &frame, const FrameLineage &report) {
    for (const auto &grain : report.grains) {
        const double volume = grain.voxels * dx_ * dx_ * dx_;
        static constexpr double pi = 3.14159265358979323846;
        grains_ << frame.step << ',' << frame.time << ',' << grain.id << ',' << grain.orientation
                << ',' << grain.voxels << ',' << volume << ',' << std::cbrt(3 * volume / (4 * pi));
        if (grain.change) {
            const auto &change = *grain.change;
            grains_ << ',' << change.net << ',' << change.gained << ',' << change.lost << '\n';
        } else {
            grains_ << ",,,\n";
        }
    }
    const auto before = report.previous_step < 0 ? "" : std::to_string(report.previous_step);
    for (const auto &event : report.events) {
        events_ << frame.step << ',' << before << ',' << event_name(event.kind) << ',';
        write_ids(events_, event.predecessors);
        events_ << ',';
        write_ids(events_, event.successors);
        events_ << '\n';
    }
}

void TrackingOutput::write(const Snapshot &frame, const FrameLineage &report, const GrainIds &ids,
                           const grain_gpu::DeviceBuffer<int> &labels) {
    write_lineage(frame, report);
    if (export_all_ || export_steps_.count(frame.step)) {
        grain_gpu::download(host_volume_, labels);
        write_persistent_ids(staging_, "grain_ids_", frame.step, host_volume_, ids);
    }
    if (export_all_)
        volume_frames_ << frame.step << ',' << frame.time << ',' << nx_ << ',' << ny_ << ',' << nz_ << '\n';
    for (auto &slice : slices_) {
        grain_gpu::download_slice(labels, slice.geometry, *device_slice_, host_slice_);
        write_persistent_ids(slice.directory, "slice_ids_", frame.step, host_slice_, ids);
        slice.frames << frame.step << ',' << frame.time << ',' << slice.geometry.width << ','
                     << slice.geometry.height << '\n';
    }
}

void TrackingOutput::finish() {
    grains_.close();
    events_.close();
    if (export_all_)
        volume_frames_.close();
    for (auto &slice : slices_)
        slice.frames.close();
    std::filesystem::rename(staging_, directory_);
}

} // namespace phasefield::tracking
