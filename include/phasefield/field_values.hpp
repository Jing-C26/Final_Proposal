#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace phasefield {

enum class FieldEncoding : std::uint8_t { fp32, fp16, fixed16 };

inline constexpr float fixed16_scale = 32768.0f;

FieldEncoding field_encoding(const std::string &name);
std::uint16_t encode_field_word(float value, FieldEncoding encoding);

inline float decode_binary16(std::uint16_t word) {
    const std::uint32_t exponent = (word >> 10) & 31;
    const std::uint32_t fraction = word & 1023;
    if (exponent == 0) {
        const float value = fraction * (1.0f / 16777216.0f);
        return word & 0x8000 ? -value : value;
    }
    const std::uint32_t bits = (static_cast<std::uint32_t>(word & 0x8000) << 16)
        | ((exponent == 31 ? 255 : exponent + 112) << 23) | (fraction << 13);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct PackedField {
    std::vector<std::uint16_t> words;
    FieldEncoding encoding = FieldEncoding::fp16;
};

class FieldView {
public:
    FieldView() = default;
    FieldView(const std::vector<float> &values)
        : floats_(values.data()), count_(values.size()) {}
    FieldView(const PackedField &field)
        : words_(field.words.data()), count_(field.words.size()), encoding_(field.encoding) {}

    explicit operator bool() const { return count_ != 0; }
    std::size_t size() const { return count_; }
    FieldEncoding encoding() const { return encoding_; }
    const float *floats() const { return floats_; }
    const std::uint16_t *words() const { return words_; }

    float operator[](std::size_t index) const {
        if (encoding_ == FieldEncoding::fp32)
            return floats_[index];
        if (encoding_ == FieldEncoding::fixed16)
            return words_[index] * (1.0f / fixed16_scale);
        return decode_binary16(words_[index]);
    }

private:
    const float *floats_ = nullptr;
    const std::uint16_t *words_ = nullptr;
    std::size_t count_ = 0;
    FieldEncoding encoding_ = FieldEncoding::fp32;
};

} // namespace phasefield
