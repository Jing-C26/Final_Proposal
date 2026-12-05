#pragma once

#include "phasefield/field_values.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace phasefield {

// PFIELD1 stores cell-major fields, with fixed-width little-endian metadata.
struct FieldShape {
    std::array<std::uint32_t, 4> dimensions{}; // nx, ny, nz, q; zero for raw FP32
    std::size_t values = 0;
};

void write_phase_field(const std::filesystem::path &stem, FieldView values,
                       const std::array<std::uint32_t, 4> &dimensions,
                       const std::string &encoding);

class PhaseFieldReader {
public:
    explicit PhaseFieldReader(const std::filesystem::path &path);
    const FieldShape &shape() const { return shape_; }
    void read(float *values, std::size_t count);

private:
    std::ifstream input_;
    FieldShape shape_;
    std::uint32_t encoding_ = 0;
    std::vector<unsigned char> buffer_;
};

} // namespace phasefield
