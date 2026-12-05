#pragma once

#include "phasefield/types.hpp"

#include <filesystem>
#include <string>

namespace phasefield {

// Writes the final field and phi_midplane.pgm into config.output_dir.
void write_field_outputs(const Config &config, const RunResult &result,
                         const FieldAnalysis &analysis);

// Writes run_summary.txt (and echoes it to stdout). Called last so that the
// summary can include the cost of every earlier stage.
void write_run_summary(const Config &config, const char *backend,
                       const RunResult &result, const FieldAnalysis &analysis);

// Writes a cell-major full field, appending the extension for its encoding.
void write_field(const Config &config, const std::filesystem::path &stem,
                 const std::vector<float> &eta);
void write_orientations(const std::string &path, const std::vector<std::int8_t> &orientations);

} // namespace phasefield
