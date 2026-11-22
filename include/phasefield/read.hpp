#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

inline constexpr const char *default_input_file = "phasefield.in";

Config read_config();
void validate_config(const Config &config);

} // namespace phasefield
