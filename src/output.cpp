#include "phasefield/output.hpp"
#include "phasefield/field_io.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace phasefield {
namespace {

void write_midplane_phi(const Config &config, const FieldAnalysis &analysis) {
    const std::size_t expected = static_cast<std::size_t>(config.nx) * config.ny;
    if (analysis.midplane_phi.size() != expected)
        throw std::invalid_argument("mid-plane image size does not match configuration");

    std::ofstream output(std::filesystem::path(config.output_dir) / "phi_midplane.pgm",
                         std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open phi_midplane.pgm");
    output << "P5\n" << config.nx << ' ' << config.ny << "\n255\n";
    output.write(reinterpret_cast<const char *>(analysis.midplane_phi.data()),
                 static_cast<std::streamsize>(analysis.midplane_phi.size()));
    if (!output)
        throw std::runtime_error("failed while writing phi_midplane.pgm");
}

template <typename T>
void write_binary(const std::string &path, const std::vector<T> &values) {
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open " + path);
    output.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!output)
        throw std::runtime_error("failed while writing " + path);
}

void write_field(const Config &config, const std::filesystem::path &stem, FieldView eta) {
    write_phase_field(stem, eta, {static_cast<std::uint32_t>(config.nx),
                                static_cast<std::uint32_t>(config.ny),
                                static_cast<std::uint32_t>(config.nz),
                                static_cast<std::uint32_t>(config.q)}, config.field_output);
}

class SnapshotWriter {
  public:
    explicit SnapshotWriter(const Config &config)
        : config_(config), directory_(config.output_dir) {
        const auto path = directory_ / "snapshots.csv";
        log_.open(path);
        if (!log_)
            throw std::runtime_error("cannot open " + path.string());
        log_ << "step,time,mean_phi\n" << std::setprecision(10);
    }

    void operator()(int step, const SnapshotData &data) {
        log_ << step << ',' << static_cast<double>(step) * config_.dt << ','
             << data.mean_phi << '\n';
        if (!log_)
            throw std::runtime_error("failed while writing snapshots.csv");
        if (data.field || data.orientations) {
            char name[32];
            std::snprintf(name, sizeof(name), "snapshot_%08d", step);
            const auto stem = directory_ / name;
            if (data.field)
                write_field(config_, stem, data.field);
            if (data.orientations)
                write_binary(stem.string() + ".i8", *data.orientations);
        }
    }

  private:
    const Config &config_;
    const std::filesystem::path directory_;
    std::ofstream log_;
};

} // namespace

SnapshotCallback open_run_output(const Config &config) {
    std::filesystem::create_directories(config.output_dir);
    if (config.snapshot_interval <= 0)
        return {};
    const auto writer = std::make_shared<SnapshotWriter>(config);
    return [writer](int step, const SnapshotData &snapshot) {
        (*writer)(step, snapshot);
    };
}

void write_field_outputs(const Config &config, const RunResult &result,
                         const FieldAnalysis &analysis) {
    if (result.field().size() != config.values())
        throw std::invalid_argument("field size does not match configuration");
    std::filesystem::create_directories(config.output_dir);
    if (config.write_field)
        write_field(config, std::filesystem::path(config.output_dir) / "final_eta", result.field());
    write_midplane_phi(config, analysis);
}

void write_run_summary(const Config &config, const char *backend,
                       const RunResult &result, const FieldAnalysis &analysis) {
    const Timing &timing = result.timing;
    std::ostringstream text;
    text << std::setprecision(10) << "backend=" << backend << '\n'
         << "grid=" << config.nx << 'x' << config.ny << 'x' << config.nz << '\n'
         << "q=" << config.q << '\n'
         << "steps=" << config.steps << '\n'
         << "seed=" << config.seed << '\n'
         << "alpha=" << config.alpha << '\n'
         << "beta=" << config.beta << '\n'
         << "gamma=" << config.gamma << '\n'
         << "kappa=" << config.kappa << '\n'
         << "mobility=" << config.mobility << '\n'
         << "dx=" << config.dx << '\n'
         << "dt=" << config.dt << '\n'
         << "write_field=" << (config.write_field ? "true" : "false") << '\n'
         << "field_output=" << config.field_output << '\n'
         << "snapshot_interval=" << config.snapshot_interval << '\n';
    if (config.snapshot_interval > 0) {
        text << "snapshot_fields=" << (config.snapshot_fields ? "true" : "false") << '\n';
        if (config.snapshot_orientations)
            text << "orientation_min_eta=" << config.orientation_min_eta << '\n';
    }
    if (result.threads > 0)
        text << "threads=" << result.threads << '\n';
    if (timing.has_device)
        text << "cuda_layout=" << cuda_option_name(config.cuda_layout, cuda_layout_names) << '\n'
             << "cuda_update=" << cuda_option_name(result.device.update, cuda_update_names) << '\n'
             << "cuda_kernel=" << cuda_kernel_label(config.cuda_layout, result.device.update) << '\n'
             << "cuda_threads=" << config.cuda_threads << '\n'
             << "cuda_storage=" << config.cuda_storage << '\n'
             << "device_name=" << result.device.name << '\n'
             << "device_total_bytes=" << result.device.total_bytes << '\n'
             << "device_allocated_bytes=" << result.device.allocated_bytes << '\n'
             << "device_free_bytes=" << result.device.free_bytes << '\n'
             << "field_upload_bytes=" << result.device.field_upload_bytes << '\n'
             << "field_download_bytes=" << result.device.field_download_bytes << '\n'
             << "midplane_download_bytes=" << result.device.midplane_download_bytes << '\n'
             << "device_peak_bandwidth_gbs=" << result.device.peak_bandwidth_gbs << '\n';

    if (timing.has_device && config.cuda_memory_limit_mib > 0) {
        text << "cuda_memory_limit_mib=" << config.cuda_memory_limit_mib << '\n'
             << "cuda_memory_budget_bytes=" << result.device.memory_budget_bytes << '\n'
             << "cuda_streamed_steps=" << result.device.streamed_steps << '\n'
             << "cuda_streamed_bytes=" << result.device.streamed_bytes << '\n';
        if (result.device.tile_nx)
            text << "cuda_stream_tile=" << result.device.tile_nx << 'x' << result.device.tile_ny
                 << 'x' << result.device.tile_nz << '\n';
    }
    if (timing.has_device && config.cuda_sparse.enabled) {
        const auto &sparse = result.device.sparse;
        text << "cuda_sparse=true\n"
             << "cuda_sparse_threshold=" << config.cuda_sparse.threshold << '\n'
             << "cuda_sparse_check_interval=" << config.cuda_sparse.check_interval << '\n'
             << "cuda_sparse_confirmations=" << config.cuda_sparse.confirmations << '\n'
             << "cuda_sparse_work_fraction=" << config.cuda_sparse.work_fraction << '\n'
             << "cuda_sparse_storage_fraction=" << config.cuda_sparse.storage_fraction << '\n'
             << "cuda_sparse_checks=" << sparse.checks << '\n'
             << "cuda_sparse_skipped_checks=" << sparse.skipped_checks << '\n'
             << "cuda_sparse_switch_step=" << sparse.switch_step << '\n'
             << "cuda_sparse_last_work_fraction=" << sparse.last_work_fraction << '\n'
             << "cuda_sparse_last_storage_fraction=" << sparse.last_storage_fraction << '\n'
             << "cuda_sparse_allocated_bytes=" << sparse.allocated_bytes << '\n'
             << "cuda_sparse_peak_bytes=" << sparse.sparse_peak_bytes << '\n'
             << "cuda_sparse_transition_peak_bytes=" << sparse.transition_peak_bytes << '\n'
             << "cuda_sparse_buffer_growths=" << sparse.growths << '\n'
             << "cuda_sparse_probe_extra_bytes=" << sparse.probe_extra_bytes << '\n'
             << "cuda_sparse_compact_download_bytes=" << sparse.compact_download_bytes << '\n'
             << "cuda_sparse_snapshot_ms=" << sparse.snapshot_ms << '\n'
             << "cuda_sparse_probe_ms=" << sparse.probe_ms << '\n'
             << "cuda_sparse_conversion_ms=" << sparse.conversion_ms << '\n'
             << "cuda_sparse_evolution_ms=" << sparse.evolution_ms << '\n';
    }

    // Stage timings in milliseconds. evolution_ms is the time-step loop only,
    // excluding snapshots and transfers, and is the number to use for speedups.
    text << "init_ms=" << timing.init_ms << '\n';
    if (timing.has_device)
        text << "device_setup_ms=" << timing.device_setup_ms << '\n'
             << "h2d_ms=" << timing.h2d_ms << '\n';
    text << "evolution_ms=" << timing.evolution_ms << '\n';
    if (config.snapshot_interval > 0)
        text << "snapshot_ms=" << timing.snapshot_ms << '\n';
    if (timing.has_device)
        text << "d2h_ms=" << timing.d2h_ms << '\n';
    text << "analysis_ms=" << timing.analysis_ms << '\n'
         << "output_ms=" << timing.output_ms << '\n'
         << "total_ms=" << timing.total_ms << '\n'
         << "mean_phi=" << analysis.mean_phi << '\n';

    std::filesystem::create_directories(config.output_dir);
    std::ofstream output(std::filesystem::path(config.output_dir) / "run_summary.txt");
    if (!output)
        throw std::runtime_error("cannot open run_summary.txt");
    output << text.str();
    std::cout << text.str();
}

} // namespace phasefield
