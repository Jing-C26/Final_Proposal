#include "phasefield/output.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace phasefield {
namespace {

void write_final_field(const Config &config, const std::vector<float> &eta) {
    std::ofstream output(std::filesystem::path(config.output_dir) / "final_eta.f32",
                         std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open final_eta.f32");
    output.write(reinterpret_cast<const char *>(eta.data()),
                 static_cast<std::streamsize>(eta.size() * sizeof(float)));
    if (!output)
        throw std::runtime_error("failed while writing final_eta.f32");
}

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

void write_run_summary(const Config &config, const char *backend,
                       const RunResult &result, const FieldAnalysis &analysis) {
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
         << "dt=" << config.dt << '\n';
    if (result.threads > 0)
        text << "threads=" << result.threads << '\n';
    text << "evolution_ms=" << result.evolution_ms << '\n'
         << "mean_phi=" << analysis.mean_phi << '\n';

    std::ofstream output(std::filesystem::path(config.output_dir) / "run_summary.txt");
    if (!output)
        throw std::runtime_error("cannot open run_summary.txt");
    output << text.str();
    std::cout << text.str();
}

} // namespace

void write_outputs(const Config &config, const char *backend, const RunResult &result,
                   const FieldAnalysis &analysis) {
    if (result.eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");
    std::filesystem::create_directories(config.output_dir);
    write_final_field(config, result.eta);
    write_midplane_phi(config, analysis);
    write_run_summary(config, backend, result, analysis);
}

} // namespace phasefield
