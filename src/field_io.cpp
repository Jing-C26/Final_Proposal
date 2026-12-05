#include "phasefield/field_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace phasefield {
namespace {

constexpr char magic[] = "PFIELD1";
constexpr std::size_t header_bytes = sizeof(magic) + 5 * 4;
constexpr std::size_t chunk_values = 65536;
constexpr std::uint32_t binary16 = 1, fixed16 = 2;
constexpr float fixed_scale = 32768.0f;

std::uint32_t read_u32(const unsigned char *bytes) {
    std::uint32_t result = 0;
    for (int i = 0; i < 4; ++i)
        result |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    return result;
}

void write_u32(std::ostream &out, std::uint32_t value) {
    const unsigned char bytes[]{static_cast<unsigned char>(value),
                                static_cast<unsigned char>(value >> 8),
                                static_cast<unsigned char>(value >> 16),
                                static_cast<unsigned char>(value >> 24)};
    out.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
}

std::size_t value_count(const std::array<std::uint32_t, 4> &dimensions) {
    std::size_t count = 1;
    for (const auto dim : dimensions) {
        if (!dim || count > std::numeric_limits<std::size_t>::max() / dim)
            throw std::runtime_error("invalid phase field dimensions");
        count *= dim;
    }
    return count;
}

// Round a right shift to nearest with ties to even.
std::uint32_t round_shift(std::uint32_t value, unsigned shift) {
    const auto quotient = value >> shift;
    return (value + (std::uint32_t{1} << (shift - 1)) - 1 + (quotient & 1)) >> shift;
}

std::uint16_t encode_half(float value) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const auto sign = (bits >> 16) & 0x8000;
    const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127;
    const auto fraction = bits & 0x7fffff;
    if (exponent > 15)
        return static_cast<std::uint16_t>(sign | (std::isnan(value) ? 0x7e00 : 0x7c00));
    if (exponent < -25)
        return static_cast<std::uint16_t>(sign);
    if (exponent < -14)
        return static_cast<std::uint16_t>(sign | round_shift(fraction | 0x800000, -exponent - 1));
    return static_cast<std::uint16_t>(sign | (((exponent + 15) << 10) + round_shift(fraction, 13)));
}

std::uint16_t encode_fixed(float value) {
    if (!std::isfinite(value))
        throw std::runtime_error("fixed16 cannot encode a non-finite phase field value");
    const float scaled = std::clamp(value * fixed_scale, 0.0f, 65535.0f);
    const auto integer = static_cast<unsigned>(scaled);
    const float fraction = scaled - integer;
    return static_cast<std::uint16_t>(integer + (fraction > 0.5f ||
                                               (fraction == 0.5f && (integer & 1))));
}

} // namespace

FieldEncoding field_encoding(const std::string &name) {
    if (name == "fp32")
        return FieldEncoding::fp32;
    if (name == "fp16")
        return FieldEncoding::fp16;
    if (name == "fixed16")
        return FieldEncoding::fixed16;
    throw std::invalid_argument("unknown field encoding: " + name);
}

std::uint16_t encode_field_word(float value, FieldEncoding encoding) {
    return encoding == FieldEncoding::fp16 ? encode_half(value) : encode_fixed(value);
}

void write_phase_field(const std::filesystem::path &stem, FieldView values,
                       const std::array<std::uint32_t, 4> &dimensions,
                       const std::string &encoding_name) {
    if (values.size() != value_count(dimensions))
        throw std::runtime_error("phase field size does not match dimensions");
    const auto encoding = field_encoding(encoding_name);
    auto path = stem;
    path += encoding == FieldEncoding::fp32 ? ".f32" : ".pf16";
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    if (encoding == FieldEncoding::fp32 && values.floats()) {
        output.write(reinterpret_cast<const char *>(values.floats()), values.size() * sizeof(float));
    } else if (encoding == FieldEncoding::fp32) {
        std::vector<float> buffer(std::min(chunk_values, values.size()));
        for (std::size_t offset = 0; offset < values.size();) {
            const auto count = std::min(buffer.size(), values.size() - offset);
            for (std::size_t i = 0; i < count; ++i)
                buffer[i] = values[offset + i];
            output.write(reinterpret_cast<const char *>(buffer.data()), count * sizeof(float));
            offset += count;
        }
    } else {
        output.write(magic, sizeof(magic));
        write_u32(output, encoding == FieldEncoding::fp16 ? binary16 : fixed16);
        for (auto dim : dimensions)
            write_u32(output, dim);
        const auto *words = encoding == values.encoding() ? values.words() : nullptr;
        const std::uint16_t endian_probe = 1;
        if (words && *reinterpret_cast<const unsigned char *>(&endian_probe) == 1) {
            output.write(reinterpret_cast<const char *>(words), values.size() * sizeof(*words));
        } else {
            std::vector<unsigned char> buffer(2 * std::min(chunk_values, values.size()));
            for (std::size_t offset = 0; offset < values.size();) {
                const auto count = std::min(chunk_values, values.size() - offset);
                for (std::size_t i = 0; i < count; ++i) {
                    const auto bits = words ? words[offset + i]
                                            : encode_field_word(values[offset + i], encoding);
                    buffer[2 * i] = static_cast<unsigned char>(bits);
                    buffer[2 * i + 1] = static_cast<unsigned char>(bits >> 8);
                }
                output.write(reinterpret_cast<const char *>(buffer.data()), 2 * count);
                offset += count;
            }
        }
    }
    output.close();
}

PhaseFieldReader::PhaseFieldReader(const std::filesystem::path &path)
    : input_(path, std::ios::binary | std::ios::ate) {
    if (!input_)
        throw std::runtime_error("cannot open " + path.string());
    const auto bytes = static_cast<std::streamoff>(input_.tellg());
    if (bytes < 0)
        throw std::runtime_error("cannot determine size of " + path.string());
    input_.seekg(0);
    unsigned char header[header_bytes]{};
    if (bytes >= static_cast<std::streamoff>(sizeof(magic)))
        input_.read(reinterpret_cast<char *>(header), sizeof(magic));
    if (std::memcmp(header, magic, sizeof(magic)) != 0) {
        if (path.extension() == ".pf16" || bytes % sizeof(float))
            throw std::runtime_error("invalid phase field file " + path.string());
        shape_.values = static_cast<std::size_t>(bytes) / sizeof(float);
        input_.seekg(0);
        return;
    }
    input_.read(reinterpret_cast<char *>(header + sizeof(magic)), header_bytes - sizeof(magic));
    encoding_ = read_u32(header + sizeof(magic));
    if (!input_ || (encoding_ != binary16 && encoding_ != fixed16))
        throw std::runtime_error("invalid PFIELD1 header in " + path.string());
    for (std::size_t i = 0; i < shape_.dimensions.size(); ++i)
        shape_.dimensions[i] = read_u32(header + sizeof(magic) + (i + 1) * 4);
    shape_.values = value_count(shape_.dimensions);
    const auto payload = static_cast<std::uintmax_t>(bytes) - header_bytes;
    if (payload % 2 || payload / 2 != shape_.values)
        throw std::runtime_error("wrong PFIELD1 payload size in " + path.string());
}

void PhaseFieldReader::read(float *values, std::size_t count) {
    if (!encoding_) {
        if (!input_.read(reinterpret_cast<char *>(values), count * sizeof(float)))
            throw std::runtime_error("failed reading raw FP32 phase field");
        return;
    }
    buffer_.resize(2 * std::min(count, chunk_values));
    while (count) {
        const auto chunk = std::min(count, chunk_values);
        if (!input_.read(reinterpret_cast<char *>(buffer_.data()), 2 * chunk))
            throw std::runtime_error("failed reading PFIELD1 payload");
        for (std::size_t i = 0; i < chunk; ++i) {
            const auto bits = static_cast<std::uint16_t>(buffer_[2 * i] | (buffer_[2 * i + 1] << 8));
            values[i] = encoding_ == binary16 ? decode_binary16(bits) : bits / fixed_scale;
        }
        values += chunk;
        count -= chunk;
    }
}

} // namespace phasefield
