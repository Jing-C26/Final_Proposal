#pragma once

#include "cuda_support.cuh"
#include "storage.cuh"

#include <optional>

namespace phasefield::cuda_detail {

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns);
void transpose_field(const __half *input, __half *output, std::size_t rows, std::size_t columns);
void transpose_field(const std::uint16_t *input, std::uint16_t *output, std::size_t rows,
                     std::size_t columns);

void copy_field_to_device(const float *host, float *device, std::size_t count,
                          PackedField *initial_snapshot);
void copy_field_to_device(const float *host, __half *device, std::size_t count,
                          PackedField *initial_snapshot);
void copy_field_to_device(const float *host, std::uint16_t *device, std::size_t count,
                          PackedField *initial_snapshot);
void download_field(const float *device, float *host, std::size_t count);
void download_field(const __half *device, PackedField &host, std::size_t count);
void download_field(const std::uint16_t *device, PackedField &host, std::size_t count);

// Convert SoA to the cell-major layout used by all host consumers.
template <typename T>
const T *cell_major_field(const DeviceBuffer<T> &field, DeviceBuffer<T> &scratch,
                          bool soa, std::size_t cells, int q) {
    if (!soa)
        return field.get();
    transpose_field(field.get(), scratch.get(), q, cells);
    return scratch.get();
}

class DeviceFieldDownload {
  public:
    DeviceFieldDownload(FieldEncoding packing, std::size_t values);
    bool packs_fp32() const { return packing_.has_value(); }
    static std::size_t required_bytes(FieldEncoding packing, std::size_t values);
    std::size_t device_bytes() const;
    void release_workspace() { packing_.reset(); }
    std::size_t transferred_bytes() const { return transferred_bytes_; }

    FieldView copy(const float *source, std::vector<float> &host, PackedField &packed,
                   std::size_t count, bool finite);
    template <typename T>
    FieldView copy(const T *source, std::vector<float> &host, PackedField &packed,
                   std::size_t count, bool) {
        return copy_native(source, host, packed, count);
    }

    FieldView copy_native(const float *source, std::vector<float> &host, PackedField &,
                          std::size_t count);
    template <typename T>
    FieldView copy_native(const T *source, std::vector<float> &, PackedField &packed,
                          std::size_t count) {
        download_field(source, packed, count);
        transferred_bytes_ += count * sizeof(T);
        return packed;
    }

  private:
    void download_packed(const float *source, PackedField &host, std::size_t count, bool finite);

    const FieldEncoding output_encoding_;
    std::optional<DeviceBuffer<std::uint16_t>> packing_;
    std::size_t transferred_bytes_ = 0;
};

} // namespace phasefield::cuda_detail
