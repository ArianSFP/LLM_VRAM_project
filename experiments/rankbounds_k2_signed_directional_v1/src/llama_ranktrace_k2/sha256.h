#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ranktrace {

class sha256 {
public:
    sha256();

    void update(const void * data, std::size_t length);
    std::string final_hex();

private:
    void compress(const std::uint8_t block[64]);

    std::uint32_t state_[8];
    std::uint64_t bit_length_;
    std::uint8_t  buffer_[64];
    std::size_t   buffer_length_;
    bool          finalized_;
};

std::string sha256_bytes(const void * data, std::size_t length);
std::string sha256_file(const std::filesystem::path & path);

} // namespace ranktrace

