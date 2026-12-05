#include "phasefield/output.hpp"
#include "phasefield/field_io.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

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

} // namespace

void write_field(const Config &config, const std::filesystem::path &stem,
                 FieldView eta) {
    write_phase_field(stem, eta, {static_cast<std::uint32_t>(config.nx),
                                static_cast<std::uint32_t>(config.ny),
                                static_cast<std::uint32_t>(config.nz),
                                static_cast<std::uint32_t>(config.q)}, config.field_output);
}

void write_orientations(const std::string &path, const std::vector<std::int8_t> &orientations) {
    write_binary(path, orientations);
}

void write_field_outputs(const Config &config, const RunResult &result,
                         const FieldAnalysis &analysis) {
    if (result.field().size() != config.values())
        throw std::invalid_argument("field size does not match configuration");
    std::filesystem::create_directories(config.output_dir);
    if (config.write_field)
        write_field(config, std::filesystem::path(config.output_dir) / "final_eta",
                    result.field());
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
        text << "cuda_layout=" << config.cuda_layout << '\n'
             << "cuda_update=" << result.device.update << '\n'
             << "cuda_kernel="
             << (result.device.update == "cell_fused" ? "fused_" + config.cuda_layout :
                 result.device.update == "two_pass" && config.cuda_layout == "aos" ? "naive" :
                 result.device.update + "_" + config.cuda_layout) << '\n'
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
