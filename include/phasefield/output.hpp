#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

void write_outputs(const Config &config, const char *backend, const RunResult &result,
                   const FieldAnalysis &analysis);

} // namespace phasefield
