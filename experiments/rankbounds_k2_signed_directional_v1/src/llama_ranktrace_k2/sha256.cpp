#include "sha256.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace ranktrace {
namespace {

constexpr std::uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline std::uint32_t rotate_right(std::uint32_t value, unsigned shift) {
    return (value >> shift) | (value << (32U - shift));
}

std::string hex_digest(const std::uint8_t digest[32]) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string result(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        result[2*i]     = HEX[digest[i] >> 4U];
        result[2*i + 1] = HEX[digest[i] & 0x0fU];
    }
    return result;
}

} // namespace

sha256::sha256()
    : state_{
          0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
      },
      bit_length_(0),
      buffer_{},
      buffer_length_(0),
      finalized_(false) {
}

void sha256::compress(const std::uint8_t block[64]) {
    std::uint32_t words[64];
    for (int i = 0; i < 16; ++i) {
        words[i] =
            (static_cast<std::uint32_t>(block[4*i]) << 24U) |
            (static_cast<std::uint32_t>(block[4*i + 1]) << 16U) |
            (static_cast<std::uint32_t>(block[4*i + 2]) << 8U) |
             static_cast<std::uint32_t>(block[4*i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const std::uint32_t s0 =
            rotate_right(words[i - 15], 7) ^
            rotate_right(words[i - 15], 18) ^
            (words[i - 15] >> 3U);
        const std::uint32_t s1 =
            rotate_right(words[i - 2], 17) ^
            rotate_right(words[i - 2], 19) ^
            (words[i - 2] >> 10U);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const std::uint32_t s1 =
            rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        const std::uint32_t choose = (e & f) ^ ((~e) & g);
        const std::uint32_t temp1 = h + s1 + choose + K256[i] + words[i];
        const std::uint32_t s0 =
            rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = s0 + majority;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void sha256::update(const void * data, std::size_t length) {
    if (finalized_) {
        throw std::logic_error("sha256::update called after final_hex");
    }
    if (length == 0) {
        return;
    }
    if (data == nullptr) {
        throw std::invalid_argument("sha256::update received null data");
    }

    const auto * cursor = static_cast<const std::uint8_t *>(data);
    bit_length_ += static_cast<std::uint64_t>(length) * 8U;

    if (buffer_length_ != 0) {
        const std::size_t take = std::min<std::size_t>(64 - buffer_length_, length);
        std::memcpy(buffer_ + buffer_length_, cursor, take);
        buffer_length_ += take;
        cursor += take;
        length -= take;
        if (buffer_length_ == 64) {
            compress(buffer_);
            buffer_length_ = 0;
        }
    }

    while (length >= 64) {
        compress(cursor);
        cursor += 64;
        length -= 64;
    }

    if (length != 0) {
        std::memcpy(buffer_, cursor, length);
        buffer_length_ = length;
    }
}

std::string sha256::final_hex() {
    if (finalized_) {
        throw std::logic_error("sha256::final_hex called twice");
    }
    finalized_ = true;

    const std::uint64_t original_bit_length = bit_length_;
    buffer_[buffer_length_++] = 0x80;
    if (buffer_length_ > 56) {
        while (buffer_length_ < 64) {
            buffer_[buffer_length_++] = 0;
        }
        compress(buffer_);
        buffer_length_ = 0;
    }
    while (buffer_length_ < 56) {
        buffer_[buffer_length_++] = 0;
    }
    for (int i = 7; i >= 0; --i) {
        buffer_[buffer_length_++] =
            static_cast<std::uint8_t>(original_bit_length >> (8U*i));
    }
    compress(buffer_);

    std::uint8_t digest[32];
    for (int i = 0; i < 8; ++i) {
        digest[4*i]     = static_cast<std::uint8_t>(state_[i] >> 24U);
        digest[4*i + 1] = static_cast<std::uint8_t>(state_[i] >> 16U);
        digest[4*i + 2] = static_cast<std::uint8_t>(state_[i] >> 8U);
        digest[4*i + 3] = static_cast<std::uint8_t>(state_[i]);
    }
    return hex_digest(digest);
}

std::string sha256_bytes(const void * data, std::size_t length) {
    sha256 hash;
    hash.update(data, length);
    return hash.final_hex();
}

std::string sha256_file(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to open file read-only for SHA-256: " + path.string());
    }

    constexpr std::size_t BUFFER_SIZE = 8U * 1024U * 1024U;
    std::vector<char> buffer(BUFFER_SIZE);
    sha256 hash;
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = input.gcount();
        if (count > 0) {
            hash.update(buffer.data(), static_cast<std::size_t>(count));
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("I/O error while hashing file: " + path.string());
    }
    return hash.final_hex();
}

} // namespace ranktrace

