#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include "sha256.h"
#include "trace-writer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cfenv>
#include <cerrno>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

#ifndef RANKTRACE_LLAMA_COMMIT
#define RANKTRACE_LLAMA_COMMIT "unknown"
#endif
#ifndef RANKTRACE_Q8_REPACK_DISABLED
#define RANKTRACE_Q8_REPACK_DISABLED 0
#endif

namespace fs = std::filesystem;

namespace ranktrace {
namespace {

constexpr const char * EXPECTED_QWEN_SHA256 =
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59";
constexpr const char * PINNED_Q8_AVX2_CONTRACT =
    "llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1";
constexpr std::uint32_t MXCSR_DAZ = 1U << 6;
constexpr std::uint32_t MXCSR_ROUNDING_CONTROL = 3U << 13;
constexpr std::uint32_t MXCSR_FTZ = 1U << 15;

enum class run_mode {
    callback_disabled,
    enumerate,
    capture,
};

struct capture_spec {
    std::uint64_t local_graph_ordinal = 0;
    std::string tensor_name;
    std::string operation;
    std::string dtype;
    std::array<std::int64_t, 4> shape{};
    std::array<std::uint64_t, 4> strides{};
    std::string sources_identity_sha256;
    std::string semantic_role;
    std::uint64_t expected_per_token = 1;
    std::uint64_t expected_name_multiplicity = 1;
};

struct replay_tensor_input_spec {
    std::string semantic_role;
    std::vector<replay_consumer_identity> consumers;
    int source_index = 1;
    source_snapshot source;
    std::uint64_t source_byte_count = 0;
    std::string source_identity_sha256;
    std::uint64_t expected_per_token = 1;
    std::string encoding;
};

struct replay_input_map_contract {
    std::string schema;
    std::uint64_t records_per_token = 0;
    std::uint64_t payload_bytes_per_token = 0;
    std::vector<std::string> required_semantic_roles;
    std::vector<replay_tensor_input_spec> tensor_inputs;
    std::vector<replay_consumer_identity> context_consumers;
    replay_consumer_identity context_capture_anchor;
    source_snapshot context_source;
    std::uint64_t context_byte_count = 0;
    std::string context_encoding;
    std::string context_definition;
    std::uint64_t context_attention_kv_extent = 0;
    std::string context_attention_kv_extent_definition;
    std::uint64_t context_expected_per_token = 0;
    std::string rope_context_cross_check;
};

struct options {
    run_mode mode = run_mode::enumerate;
    std::string model_path;
    std::string prompt;
    std::string teacher_text;
    std::string prompt_file;
    std::string teacher_file;
    std::vector<llama_token> teacher_token_ids;
    fs::path output_directory;
    std::string expected_model_sha256 = EXPECTED_QWEN_SHA256;
    bool skip_model_hash = false;
    bool enforce_q8_avx2_contract = false;
    std::uint32_t context_size = 256;
    int threads = 1;
    int max_committed_tokens = -1;
    std::size_t queue_items = 128;
    std::size_t queue_bytes = 256ULL * 1024ULL * 1024ULL;
    std::size_t max_tensor_bytes = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t min_system_available_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    std::size_t capture_token_offset = 0;
    std::string sample_id = "sample-0";
    std::string sequence_id = "sequence-0";
    std::string prompt_domain = "unspecified";
    std::vector<capture_spec> captures;
    fs::path capture_map_path;
    std::string capture_map_sha256;
    std::string capture_graph_sha256;
    std::uint64_t graph_node_count = 0;
    replay_input_map_contract replay_input_contract;
    bool show_help = false;
    bool show_version = false;
    bool self_test = false;
    bool write_final_logits = false;
};

struct capture_entry {
    capture_spec spec;
    std::uint64_t matched_count = 0;
    std::uint64_t retained_postgraph_count = 0;
    std::uint64_t retained_copy_count = 0;
};

struct callback_state {
    run_mode mode = run_mode::enumerate;
    bounded_writer * writer = nullptr;
    bounded_writer * retained_writer = nullptr;
    bounded_writer * replay_input_writer = nullptr;
    replay_input_map_contract replay_input_contract;
    std::map<std::uint64_t, capture_entry> capture_entries;
    std::uint64_t graph_node_count = 0;
    std::size_t max_tensor_bytes = 0;
    bool active = false;
    bool retained_active = false;
    capture_context current_context;
    std::uint64_t next_ask_ordinal = 0;
    ggml_tensor * pending_tensor = nullptr;
    std::uint64_t pending_ordinal = 0;
    std::uint64_t pending_local_ordinal = 0;
    std::string pending_role;
    std::uint64_t retained_token_index = 0;
    std::uint64_t retained_reserve_graph_count = 0;
    std::uint64_t retained_select_graph_count = 0;
    std::map<std::string, std::uint64_t> replay_input_counts;
    std::uint64_t rope_source_read_count = 0;
    std::uint64_t rope_equality_check_count = 0;
    std::uint64_t context_cross_check_count = 0;
    std::vector<std::uint8_t> pending_rope_payload;
    tensor_snapshot pending_rope_source;
    std::vector<std::uint8_t> verified_rope_payload;
    std::set<std::string> replay_roles_seen_this_token;
    std::set<std::uint64_t> replay_consumers_seen_this_token;
    bool replay_token_active = false;
    std::string graph_sha256;
    std::string capture_map_sha256;
    std::string fatal_error;
};

struct resource_snapshot {
    std::uint64_t process_working_set_bytes = 0;
    std::uint64_t process_peak_working_set_bytes = 0;
    std::uint64_t process_private_commit_bytes = 0;
    std::uint64_t process_page_fault_count = 0;
    std::uint64_t system_available_physical_bytes = 0;
    std::uint64_t process_io_read_operations = 0;
    std::uint64_t process_io_write_operations = 0;
    std::uint64_t process_io_read_bytes = 0;
    std::uint64_t process_io_write_bytes = 0;
};

struct floating_point_contract {
    bool requested = false;
    bool supported = false;
    bool verified = false;
    std::uint32_t mxcsr_before = 0;
    std::uint32_t mxcsr_after = 0;
    std::uint32_t mxcsr_final = 0;
    int fe_round_before = -1;
    int fe_round_after = -1;
    int fe_round_final = -1;
    bool verified_at_completion = false;
};

floating_point_contract configure_floating_point_contract(bool requested) {
    floating_point_contract result;
    result.requested = requested;
#if (defined(_WIN32) || defined(__linux__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    result.supported = true;
    result.mxcsr_before = _mm_getcsr();
    result.fe_round_before = std::fegetround();
    if (requested) {
        if (std::fesetround(FE_TONEAREST) != 0) {
            throw std::runtime_error(
                "failed to set the C floating-point environment to FE_TONEAREST");
        }
        const std::uint32_t desired =
            _mm_getcsr() &
            ~(MXCSR_DAZ | MXCSR_ROUNDING_CONTROL | MXCSR_FTZ);
        _mm_setcsr(desired);
    }
    result.mxcsr_after = _mm_getcsr();
    result.fe_round_after = std::fegetround();
    result.mxcsr_final = result.mxcsr_after;
    result.fe_round_final = result.fe_round_after;
    result.verified =
        !requested ||
        (((result.mxcsr_after &
           (MXCSR_DAZ | MXCSR_ROUNDING_CONTROL | MXCSR_FTZ)) == 0) &&
         result.fe_round_after == FE_TONEAREST);
#else
    if (requested) {
        throw std::runtime_error(
            "--enforce-q8-avx2-contract requires Linux or Windows x86-64");
    }
#endif
    if (requested && !result.verified) {
        throw std::runtime_error(
            "unable to establish RN-even MXCSR with FTZ=0 and DAZ=0");
    }
    return result;
}

void verify_floating_point_contract(floating_point_contract & result) {
#if (defined(_WIN32) || defined(__linux__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    result.mxcsr_final = _mm_getcsr();
    result.fe_round_final = std::fegetround();
    result.verified_at_completion =
        !result.requested ||
        (((result.mxcsr_final &
           (MXCSR_DAZ | MXCSR_ROUNDING_CONTROL | MXCSR_FTZ)) == 0) &&
         result.fe_round_final == FE_TONEAREST);
#else
    result.verified_at_completion = !result.requested;
#endif
    if (result.requested && !result.verified_at_completion) {
        throw std::runtime_error(
            "the Q8 AVX2 floating-point contract changed during execution");
    }
}

void verify_avx2_fma_host(bool requested) {
    if (!requested) {
        return;
    }
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        throw std::runtime_error(
            "the pinned Q8 contract requires an x86 CPU with AVX2 and FMA");
    }
#elif defined(_WIN32) && defined(_M_X64)
    int registers[4]{};
    __cpuidex(registers, 7, 0);
    const bool avx2 = (registers[1] & (1 << 5)) != 0;
    __cpuidex(registers, 1, 0);
    const bool fma = (registers[2] & (1 << 12)) != 0;
    if (!avx2 || !fma) {
        throw std::runtime_error(
            "the pinned Q8 contract requires an x86 CPU with AVX2 and FMA");
    }
#else
    throw std::runtime_error(
        "the pinned Q8 contract cannot verify AVX2/FMA on this compiler target");
#endif
}

std::string hex_u32(std::uint32_t value) {
    std::ostringstream output;
    output << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
    return output.str();
}

struct backend_lifetime {
    backend_lifetime() {
        llama_backend_init();
    }
    ~backend_lifetime() {
        llama_backend_free();
    }
};

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

resource_snapshot query_resource_snapshot() {
#if defined(_WIN32)
    resource_snapshot result;

    MEMORYSTATUSEX memory_status{};
    memory_status.dwLength = sizeof(memory_status);
    if (!GlobalMemoryStatusEx(&memory_status)) {
        throw std::runtime_error(
            "GlobalMemoryStatusEx failed with Windows error " +
            std::to_string(GetLastError()));
    }
    result.system_available_physical_bytes =
        static_cast<std::uint64_t>(memory_status.ullAvailPhys);

    PROCESS_MEMORY_COUNTERS_EX process_memory{};
    if (!GetProcessMemoryInfo(
            GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&process_memory),
            sizeof(process_memory))) {
        throw std::runtime_error(
            "GetProcessMemoryInfo failed with Windows error " +
            std::to_string(GetLastError()));
    }
    result.process_working_set_bytes =
        static_cast<std::uint64_t>(process_memory.WorkingSetSize);
    result.process_peak_working_set_bytes =
        static_cast<std::uint64_t>(process_memory.PeakWorkingSetSize);
    result.process_private_commit_bytes =
        static_cast<std::uint64_t>(process_memory.PrivateUsage);
    result.process_page_fault_count =
        static_cast<std::uint64_t>(process_memory.PageFaultCount);

    IO_COUNTERS io{};
    if (!GetProcessIoCounters(GetCurrentProcess(), &io)) {
        throw std::runtime_error(
            "GetProcessIoCounters failed with Windows error " +
            std::to_string(GetLastError()));
    }
    result.process_io_read_operations =
        static_cast<std::uint64_t>(io.ReadOperationCount);
    result.process_io_write_operations =
        static_cast<std::uint64_t>(io.WriteOperationCount);
    result.process_io_read_bytes =
        static_cast<std::uint64_t>(io.ReadTransferCount);
    result.process_io_write_bytes =
        static_cast<std::uint64_t>(io.WriteTransferCount);
    return result;
#elif defined(__linux__)
    resource_snapshot result;

    struct sysinfo system_info{};
    if (::sysinfo(&system_info) != 0) {
        throw std::runtime_error(
            "sysinfo failed while reading Linux resource telemetry: " +
            std::string(std::strerror(errno)));
    }
    result.system_available_physical_bytes =
        (static_cast<std::uint64_t>(system_info.freeram) +
         static_cast<std::uint64_t>(system_info.bufferram)) *
        static_cast<std::uint64_t>(system_info.mem_unit);

    auto read_key_values = [](const fs::path & path) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error(
                "cannot open Linux telemetry file: " + path.string());
        }
        std::map<std::string, std::uint64_t> values;
        std::string line;
        while (std::getline(input, line)) {
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            std::istringstream parser(line.substr(colon + 1));
            std::uint64_t value = 0;
            if (parser >> value) {
                values.emplace(line.substr(0, colon), value);
            }
        }
        if (!input.eof()) {
            throw std::runtime_error(
                "failed reading Linux telemetry file: " + path.string());
        }
        return values;
    };
    auto required = [](const std::map<std::string, std::uint64_t> & values,
                       const char * key,
                       const fs::path & path) {
        const auto found = values.find(key);
        if (found == values.end()) {
            throw std::runtime_error(
                "Linux telemetry key '" + std::string(key) +
                "' is absent from " + path.string());
        }
        return found->second;
    };

    const fs::path meminfo_path = "/proc/meminfo";
    const auto meminfo = read_key_values(meminfo_path);
    result.system_available_physical_bytes =
        required(meminfo, "MemAvailable", meminfo_path) * 1024ULL;

    const fs::path status_path = "/proc/self/status";
    const auto status = read_key_values(status_path);
    result.process_working_set_bytes =
        required(status, "VmRSS", status_path) * 1024ULL;
    result.process_peak_working_set_bytes =
        required(status, "VmHWM", status_path) * 1024ULL;
    result.process_private_commit_bytes =
        (required(status, "VmData", status_path) +
         required(status, "VmStk", status_path)) * 1024ULL;

    struct rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error(
            "getrusage failed while reading Linux resource telemetry: " +
            std::string(std::strerror(errno)));
    }
    result.process_page_fault_count =
        static_cast<std::uint64_t>(usage.ru_minflt) +
        static_cast<std::uint64_t>(usage.ru_majflt);
    result.process_peak_working_set_bytes = std::max(
        result.process_peak_working_set_bytes,
        static_cast<std::uint64_t>(usage.ru_maxrss) * std::uint64_t{1024});

    const fs::path io_path = "/proc/self/io";
    const auto io = read_key_values(io_path);
    result.process_io_read_operations = required(io, "syscr", io_path);
    result.process_io_write_operations = required(io, "syscw", io_path);
    result.process_io_read_bytes = required(io, "read_bytes", io_path);
    result.process_io_write_bytes = required(io, "write_bytes", io_path);
    return result;
#else
    throw std::runtime_error(
        "resource telemetry is implemented only for Linux and Windows");
#endif
}

const char * resource_counter_semantics() {
#if defined(_WIN32)
    return "Windows GlobalMemoryStatusEx/GetProcessMemoryInfo/GetProcessIoCounters; process I/O is not asserted to equal physical storage traffic";
#elif defined(__linux__)
    return "Linux sysinfo/getrusage plus /proc/meminfo,/proc/self/status,/proc/self/io; read_bytes/write_bytes are storage-layer bytes attributed by the kernel and are not asserted to equal device traffic";
#else
    return "unsupported";
#endif
}

std::string resource_snapshot_json(const resource_snapshot & snapshot) {
    std::ostringstream output;
    output
        << "{\"process_working_set_bytes\":"
        << snapshot.process_working_set_bytes
        << ",\"process_peak_working_set_bytes\":"
        << snapshot.process_peak_working_set_bytes
        << ",\"process_private_commit_bytes\":"
        << snapshot.process_private_commit_bytes
        << ",\"process_page_fault_count\":"
        << snapshot.process_page_fault_count
        << ",\"system_available_physical_bytes\":"
        << snapshot.system_available_physical_bytes
        << ",\"process_io_read_operations\":"
        << snapshot.process_io_read_operations
        << ",\"process_io_write_operations\":"
        << snapshot.process_io_write_operations
        << ",\"process_io_read_bytes\":"
        << snapshot.process_io_read_bytes
        << ",\"process_io_write_bytes\":"
        << snapshot.process_io_write_bytes << '}';
    return output.str();
}

std::uint64_t saturating_difference(
    std::uint64_t end,
    std::uint64_t start) {
    return end >= start ? end - start : 0;
}

std::string lower_ascii(std::string value) {
    std::transform(
        value.begin(), value.end(), value.begin(),
        [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        });
    return value;
}

bool is_sha256(const std::string & value) {
    if (value.size() != 64) {
        return false;
    }
    return std::all_of(value.begin(), value.end(), [](unsigned char character) {
        return std::isxdigit(character) != 0;
    });
}

std::uint64_t parse_u64(const std::string & text, const char * option_name) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument(
            std::string(option_name) + " requires a non-negative integer");
    }
    std::size_t consumed = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &consumed, 10);
    } catch (...) {
        throw std::invalid_argument(
            std::string(option_name) + " requires a non-negative integer");
    }
    if (consumed != text.size()) {
        throw std::invalid_argument(
            std::string(option_name) + " requires a non-negative integer");
    }
    return static_cast<std::uint64_t>(value);
}

int parse_int(const std::string & text, const char * option_name) {
    std::size_t consumed = 0;
    long long value = 0;
    try {
        value = std::stoll(text, &consumed, 10);
    } catch (...) {
        throw std::invalid_argument(
            std::string(option_name) + " requires an integer");
    }
    if (consumed != text.size() ||
        value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            std::string(option_name) + " requires an in-range integer");
    }
    return static_cast<int>(value);
}

std::string read_file(const fs::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open text input read-only: " + path.string());
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("failed reading text input: " + path.string());
    }
    return contents.str();
}

bool valid_semantic_role(const std::string & role) {
    return !role.empty() && role.size() <= 96 &&
        std::all_of(role.begin(), role.end(), [](unsigned char character) {
            return std::islower(character) != 0 ||
                std::isdigit(character) != 0 || character == '_';
        });
}

constexpr std::array<const char *, 6> RETAINED_EQUIVALENCE_ROLES = {
    "layer38_recurrent_state_before",
    "layer38_recurrent_state_after",
    "layer38_routed_aggregate",
    "layer39_routed_aggregate",
    "final_hidden_state",
    "final_logits",
};

bool is_retained_equivalence_role(const std::string & role) {
    return std::find_if(
        RETAINED_EQUIVALENCE_ROLES.begin(),
        RETAINED_EQUIVALENCE_ROLES.end(),
        [&](const char * expected) { return role == expected; }) !=
        RETAINED_EQUIVALENCE_ROLES.end();
}

std::vector<std::string> split_exact(
    const std::string & value,
    char separator) {
    std::vector<std::string> fields;
    std::size_t begin = 0;
    while (true) {
        const std::size_t end = value.find(separator, begin);
        fields.push_back(value.substr(begin, end - begin));
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return fields;
}

template<typename T>
std::array<T, 4> parse_four_nonnegative(
    const std::string & value,
    const char * field_name,
    bool require_positive) {
    const std::vector<std::string> fields = split_exact(value, ',');
    if (fields.size() != 4) {
        throw std::invalid_argument(
            std::string(field_name) + " must contain four comma-separated integers");
    }
    std::array<T, 4> result{};
    for (std::size_t index = 0; index < fields.size(); ++index) {
        const std::uint64_t parsed = parse_u64(fields[index], field_name);
        if ((require_positive && parsed == 0) ||
            parsed > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) {
            throw std::invalid_argument(
                std::string(field_name) +
                " entries must be non-negative, in range, and positive when required");
        }
        result[index] = static_cast<T>(parsed);
    }
    return result;
}

capture_spec parse_capture_map_entry(
    const std::vector<std::string> & fields,
    std::size_t line_number) {
    if (fields.size() != 10) {
        throw std::invalid_argument(
            "capture map line " + std::to_string(line_number) +
            " must contain exactly 10 tab-separated fields");
    }
    capture_spec result;
    result.local_graph_ordinal =
        parse_u64(fields[0], "capture-map local_graph_ordinal");
    result.tensor_name = fields[1];
    result.operation = fields[2];
    result.dtype = fields[3];
    result.shape = parse_four_nonnegative<std::int64_t>(
        fields[4], "capture-map shape", false);
    result.strides = parse_four_nonnegative<std::uint64_t>(
        fields[5], "capture-map byte_strides", true);
    result.sources_identity_sha256 = lower_ascii(fields[6]);
    result.semantic_role = fields[7];
    result.expected_per_token =
        parse_u64(fields[8], "capture-map expected_per_token");
    result.expected_name_multiplicity =
        parse_u64(fields[9], "capture-map expected_name_multiplicity");
    if (result.tensor_name.empty() || result.operation.empty() ||
        result.dtype.empty()) {
        throw std::invalid_argument(
            "capture map identity fields cannot be empty at line " +
            std::to_string(line_number));
    }
    if (!is_sha256(result.sources_identity_sha256)) {
        throw std::invalid_argument(
            "capture map sources_identity_sha256 is invalid at line " +
            std::to_string(line_number));
    }
    if (!valid_semantic_role(result.semantic_role)) {
        throw std::invalid_argument(
            "unsupported capture-map semantic role: " + result.semantic_role);
    }
    if (result.expected_per_token != 1) {
        throw std::invalid_argument(
            "each ordinal-qualified capture-map entry must have expected_per_token=1");
    }
    if (result.expected_name_multiplicity == 0) {
        throw std::invalid_argument(
            "capture-map expected_name_multiplicity must be positive");
    }
    return result;
}

std::vector<std::string> split_nonempty_csv(
    const std::string & value,
    const char * field_name) {
    const std::vector<std::string> fields = split_exact(value, ',');
    if (fields.empty() ||
        std::any_of(fields.begin(), fields.end(), [](const std::string & field) {
            return field.empty();
        })) {
        throw std::invalid_argument(
            std::string(field_name) + " must contain non-empty CSV fields");
    }
    return fields;
}

std::string replay_singleton_source_identity_sha256(
    const source_snapshot & source) {
    std::ostringstream canonical;
    canonical << "ranktrace-source-identity-v1\n"
        << source.name.size() << ':' << source.name
        << source.operation.size() << ':' << source.operation
        << source.dtype.size() << ':' << source.dtype
        << '|';
    for (const std::int64_t value : source.shape) {
        canonical << value << ',';
    }
    canonical << '|';
    for (const std::uint64_t value : source.strides) {
        canonical << value << ',';
    }
    canonical << '\n';
    const std::string value = canonical.str();
    return sha256_bytes(value.data(), value.size());
}

std::vector<std::string> replay_metadata_keys() {
    std::vector<std::string> keys = {
        "replay_input_schema",
        "replay_input_records_per_token",
        "replay_input_payload_bytes_per_token",
        "replay_input_required_semantic_roles",
    };
    const auto append_tensor = [&](const std::string & role, bool rope) {
        const std::string prefix = "replay_input_" + role + '_';
        keys.push_back(prefix + "consumer_ordinal");
        keys.push_back(prefix + "consumer_identity_sha256");
        if (rope) {
            keys.push_back(prefix + "verifier_consumer_ordinal");
            keys.push_back(prefix + "verifier_consumer_identity_sha256");
        }
        for (const char * suffix : {
                 "source_index", "source_name", "source_operation",
                 "source_dtype", "source_shape", "source_byte_strides",
                 "source_byte_count", "source_identity_sha256",
                 "expected_per_token", "encoding"}) {
            keys.push_back(prefix + suffix);
        }
    };
    append_tensor("rope_position_input", true);
    append_tensor("k_cache_write_indices", false);
    append_tensor("v_cache_write_indices", false);
    append_tensor("attention_kq_mask", false);
    for (const char * key : {
             "replay_input_context_length_consumer_ordinals",
             "replay_input_context_length_consumer_identities_sha256",
             "replay_input_context_length_capture_anchor_ordinal",
             "replay_input_context_length_capture_anchor_identity_sha256",
             "replay_input_context_length_dtype",
             "replay_input_context_length_shape",
             "replay_input_context_length_byte_strides",
             "replay_input_context_length_byte_count",
             "replay_input_context_length_encoding",
             "replay_input_context_length_definition",
             "replay_input_context_length_attention_kv_extent",
             "replay_input_context_length_attention_kv_extent_definition",
             "replay_input_context_length_expected_per_token",
             "replay_input_rope_context_cross_check"}) {
        keys.push_back(key);
    }
    return keys;
}

replay_consumer_identity parse_consumer_identity(
    const std::map<std::string, std::string> & metadata,
    const std::string & ordinal_key,
    const std::string & identity_key) {
    const auto ordinal_found = metadata.find(ordinal_key);
    const auto identity_found = metadata.find(identity_key);
    if (ordinal_found == metadata.end() || identity_found == metadata.end()) {
        throw std::invalid_argument(
            "capture map is missing replay consumer metadata: " + ordinal_key);
    }
    replay_consumer_identity result;
    result.local_graph_ordinal = parse_u64(
        ordinal_found->second, ordinal_key.c_str());
    result.graph_identity_sha256 = lower_ascii(identity_found->second);
    if (!is_sha256(result.graph_identity_sha256)) {
        throw std::invalid_argument(
            "invalid replay consumer identity SHA: " + identity_key);
    }
    return result;
}

replay_tensor_input_spec parse_replay_tensor_input(
    const std::map<std::string, std::string> & metadata,
    const std::string & role,
    bool rope) {
    const std::string prefix = "replay_input_" + role + '_';
    const auto required = [&](const std::string & suffix) -> const std::string & {
        const auto found = metadata.find(prefix + suffix);
        if (found == metadata.end() || found->second.empty()) {
            throw std::invalid_argument(
                "capture map is missing replay metadata key #" +
                prefix + suffix);
        }
        return found->second;
    };
    replay_tensor_input_spec result;
    result.semantic_role = role;
    result.consumers.push_back(parse_consumer_identity(
        metadata, prefix + "consumer_ordinal",
        prefix + "consumer_identity_sha256"));
    if (rope) {
        result.consumers.push_back(parse_consumer_identity(
            metadata, prefix + "verifier_consumer_ordinal",
            prefix + "verifier_consumer_identity_sha256"));
    }
    result.source_index = parse_int(required("source_index"), "replay source_index");
    if (result.source_index != 1) {
        throw std::invalid_argument("replay tensor source_index must equal 1");
    }
    result.source.name = required("source_name");
    result.source.operation = required("source_operation");
    result.source.dtype = required("source_dtype");
    result.source.shape = parse_four_nonnegative<std::int64_t>(
        required("source_shape"), "replay source_shape", true);
    result.source.strides = parse_four_nonnegative<std::uint64_t>(
        required("source_byte_strides"),
        "replay source_byte_strides", true);
    result.source_byte_count = parse_u64(
        required("source_byte_count"), "replay source_byte_count");
    result.source_identity_sha256 = lower_ascii(required("source_identity_sha256"));
    if (!is_sha256(result.source_identity_sha256) ||
        replay_singleton_source_identity_sha256(result.source) !=
            result.source_identity_sha256) {
        throw std::invalid_argument(
            "replay singleton source identity SHA differs for " + role);
    }
    result.expected_per_token = parse_u64(
        required("expected_per_token"), "replay expected_per_token");
    result.encoding = required("encoding");
    if (result.expected_per_token != 1 ||
        result.encoding != "raw_tensor_bytes") {
        throw std::invalid_argument(
            "replay tensor multiplicity/encoding differs for " + role);
    }
    return result;
}

replay_input_map_contract parse_replay_input_contract(
    const std::map<std::string, std::string> & metadata,
    const std::vector<std::string> & metadata_order,
    const std::vector<capture_spec> & captures) {
    const std::vector<std::string> base_keys = {
        "schema", "graph_node_count", "graph_sha256",
        "model_sha256", "llama_cpp_commit",
    };
    std::vector<std::string> expected_order = base_keys;
    const std::vector<std::string> replay_keys = replay_metadata_keys();
    expected_order.insert(
        expected_order.end(), replay_keys.begin(), replay_keys.end());
    if (metadata_order != expected_order) {
        throw std::invalid_argument(
            "capture-map pre-header key order differs from the locked replay schema");
    }
    const auto required = [&](const char * key) -> const std::string & {
        const auto found = metadata.find(key);
        if (found == metadata.end() || found->second.empty()) {
            throw std::invalid_argument(
                "capture map is missing metadata key #" + std::string(key));
        }
        return found->second;
    };
    replay_input_map_contract result;
    result.schema = required("replay_input_schema");
    result.records_per_token = parse_u64(
        required("replay_input_records_per_token"),
        "replay_input_records_per_token");
    result.payload_bytes_per_token = parse_u64(
        required("replay_input_payload_bytes_per_token"),
        "replay_input_payload_bytes_per_token");
    result.required_semantic_roles = split_nonempty_csv(
        required("replay_input_required_semantic_roles"),
        "replay_input_required_semantic_roles");
    const std::vector<std::string> expected_roles = {
        "rope_position_input", "k_cache_write_indices",
        "v_cache_write_indices", "attention_kq_mask", "context_length",
    };
    if (result.schema != "rankbounds-k2-replay-input-capture-map-v1" ||
        result.records_per_token != 5 ||
        result.payload_bytes_per_token != 5152 ||
        result.required_semantic_roles != expected_roles) {
        throw std::invalid_argument("global replay-input capture-map contract differs");
    }
    result.tensor_inputs = {
        parse_replay_tensor_input(metadata, "rope_position_input", true),
        parse_replay_tensor_input(metadata, "k_cache_write_indices", false),
        parse_replay_tensor_input(metadata, "v_cache_write_indices", false),
        parse_replay_tensor_input(metadata, "attention_kq_mask", false),
    };
    const auto require_tensor_contract = [&result](
        std::size_t index,
        const char * role,
        const char * name,
        const char * dtype,
        const std::array<std::int64_t, 4> & shape,
        const std::array<std::uint64_t, 4> & strides,
        std::uint64_t byte_count,
        std::size_t consumer_count) {
        const replay_tensor_input_spec & input = result.tensor_inputs.at(index);
        if (input.semantic_role != role || input.source.name != name ||
            input.source.operation != "NONE" || input.source.dtype != dtype ||
            input.source.shape != shape || input.source.strides != strides ||
            input.source_byte_count != byte_count ||
            input.consumers.size() != consumer_count) {
            throw std::invalid_argument(
                "frozen replay tensor contract differs for " +
                std::string(role));
        }
    };
    require_tensor_contract(
        0, "rope_position_input", "leaf_70", "i32",
        {4, 1, 1, 1}, {4, 16, 16, 16}, 16, 2);
    require_tensor_contract(
        1, "k_cache_write_indices", "leaf_74", "i64",
        {1, 1, 1, 1}, {8, 8, 8, 8}, 8, 1);
    require_tensor_contract(
        2, "v_cache_write_indices", "leaf_76", "i64",
        {512, 1, 1, 1}, {8, 4096, 4096, 4096}, 4096, 1);
    require_tensor_contract(
        3, "attention_kq_mask", "attn_inp_kq_mask", "f32",
        {256, 1, 1, 1}, {4, 1024, 1024, 1024}, 1024, 1);
    std::set<std::uint64_t> tensor_consumer_ordinals;
    for (const replay_tensor_input_spec & input : result.tensor_inputs) {
        for (const replay_consumer_identity & consumer : input.consumers) {
            if (!tensor_consumer_ordinals.insert(
                    consumer.local_graph_ordinal).second) {
                throw std::invalid_argument(
                    "replay tensor consumer ordinals must be unique");
            }
        }
    }
    const std::vector<std::string> context_ordinals = split_nonempty_csv(
        required("replay_input_context_length_consumer_ordinals"),
        "replay_input_context_length_consumer_ordinals");
    const std::vector<std::string> context_identities = split_nonempty_csv(
        required("replay_input_context_length_consumer_identities_sha256"),
        "replay_input_context_length_consumer_identities_sha256");
    if (context_ordinals.size() != 3 || context_identities.size() != 3) {
        throw std::invalid_argument("context replay consumer count must equal three");
    }
    for (std::size_t i = 0; i < context_ordinals.size(); ++i) {
        const std::vector<std::string> pair = split_exact(context_identities[i], ':');
        if (pair.size() != 2 || pair[0] != context_ordinals[i]) {
            throw std::invalid_argument("context ordinal:identity binding differs");
        }
        replay_consumer_identity identity;
        identity.local_graph_ordinal = parse_u64(
            context_ordinals[i], "context consumer ordinal");
        identity.graph_identity_sha256 = lower_ascii(pair[1]);
        if (!is_sha256(identity.graph_identity_sha256)) {
            throw std::invalid_argument("context consumer identity SHA invalid");
        }
        result.context_consumers.push_back(std::move(identity));
    }
    result.context_capture_anchor = parse_consumer_identity(
        metadata,
        "replay_input_context_length_capture_anchor_ordinal",
        "replay_input_context_length_capture_anchor_identity_sha256");
    result.context_source.name = "ranktrace_context_length";
    result.context_source.operation = "BACKEND_SCALAR";
    result.context_source.dtype = required("replay_input_context_length_dtype");
    result.context_source.shape = parse_four_nonnegative<std::int64_t>(
        required("replay_input_context_length_shape"),
        "replay context shape", true);
    result.context_source.strides = parse_four_nonnegative<std::uint64_t>(
        required("replay_input_context_length_byte_strides"),
        "replay context strides", true);
    result.context_byte_count = parse_u64(
        required("replay_input_context_length_byte_count"),
        "replay context byte_count");
    result.context_encoding = required("replay_input_context_length_encoding");
    result.context_definition = required("replay_input_context_length_definition");
    result.context_attention_kv_extent = parse_u64(
        required("replay_input_context_length_attention_kv_extent"),
        "replay context attention_kv_extent");
    result.context_attention_kv_extent_definition = required(
        "replay_input_context_length_attention_kv_extent_definition");
    result.context_expected_per_token = parse_u64(
        required("replay_input_context_length_expected_per_token"),
        "replay context expected_per_token");
    result.rope_context_cross_check = required(
        "replay_input_rope_context_cross_check");
    if (result.context_source.dtype != "i64" ||
        result.context_source.shape != std::array<std::int64_t, 4>{1, 1, 1, 1} ||
        result.context_source.strides != std::array<std::uint64_t, 4>{8, 8, 8, 8} ||
        result.context_byte_count != 8 ||
        result.context_encoding != "little_endian_i64" ||
        result.context_definition !=
            "one_past_text_rope_position_for_single_sequence_teacher_forced_batch1" ||
        result.context_attention_kv_extent != 256 ||
        result.context_attention_kv_extent_definition !=
            "allocated_attention_mask_and_kv_cache_extent_not_logical_context_length" ||
        result.context_expected_per_token != 1 ||
        result.rope_context_cross_check !=
            "rope_positions_equal_p_p_p_zero_and_context_length_equals_p_plus_one") {
        throw std::invalid_argument("context replay-input contract differs");
    }
    if (result.context_capture_anchor.local_graph_ordinal !=
            result.context_consumers.back().local_graph_ordinal ||
        result.context_capture_anchor.graph_identity_sha256 !=
            result.context_consumers.back().graph_identity_sha256) {
        throw std::invalid_argument("context capture anchor must be the softmax consumer");
    }
    for (std::size_t index = 0; index < result.context_consumers.size(); ++index) {
        const replay_consumer_identity & expected =
            result.tensor_inputs[index + 1].consumers.front();
        const replay_consumer_identity & observed =
            result.context_consumers[index];
        if (observed.local_graph_ordinal != expected.local_graph_ordinal ||
            observed.graph_identity_sha256 != expected.graph_identity_sha256) {
            throw std::invalid_argument(
                "context consumers must bind cache-K, cache-V, and softmax in order");
        }
    }
    std::set<std::uint64_t> capture_ordinals;
    for (const capture_spec & capture : captures) {
        capture_ordinals.insert(capture.local_graph_ordinal);
    }
    std::uint64_t tensor_bytes = result.context_byte_count;
    for (const replay_tensor_input_spec & input : result.tensor_inputs) {
        tensor_bytes += input.source_byte_count;
        for (const replay_consumer_identity & consumer : input.consumers) {
            if (capture_ordinals.count(consumer.local_graph_ordinal) != 1) {
                throw std::invalid_argument("replay consumer is absent from capture entries");
            }
        }
    }
    for (const replay_consumer_identity & consumer : result.context_consumers) {
        if (capture_ordinals.count(consumer.local_graph_ordinal) != 1) {
            throw std::invalid_argument("context consumer is absent from capture entries");
        }
    }
    if (tensor_bytes != result.payload_bytes_per_token) {
        throw std::invalid_argument("replay source byte total differs from 5152");
    }
    return result;
}

void load_capture_map(options & result) {
    if (result.capture_map_path.empty()) {
        throw std::invalid_argument(
            "capture and retained-reference modes require --capture-map PATH");
    }
    if (!fs::is_regular_file(result.capture_map_path)) {
        throw std::invalid_argument(
            "capture map is not a regular file: " +
            result.capture_map_path.string());
    }
    result.capture_map_sha256 = sha256_file(result.capture_map_path);
    std::ifstream input(result.capture_map_path);
    if (!input) {
        throw std::invalid_argument(
            "cannot open capture map read-only: " +
            result.capture_map_path.string());
    }

    std::map<std::string, std::string> metadata;
    std::vector<std::string> metadata_order;
    const std::vector<std::string> expected_header = {
        "local_graph_ordinal",
        "name",
        "operation",
        "dtype",
        "shape",
        "byte_strides",
        "sources_identity_sha256",
        "semantic_role",
        "expected_per_token",
        "expected_name_multiplicity",
    };
    bool header_seen = false;
    std::string line;
    std::size_t line_number = 0;
    std::set<std::uint64_t> ordinals;
    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            throw std::invalid_argument(
                "blank line in capture map at line " +
                std::to_string(line_number));
        }
        const std::vector<std::string> fields = split_exact(line, '\t');
        if (!header_seen && !line.empty() && line.front() == '#') {
            if (fields.size() != 2 || fields[0].size() < 2) {
                throw std::invalid_argument(
                    "invalid capture-map metadata line " +
                    std::to_string(line_number));
            }
            if (!metadata.emplace(fields[0].substr(1), fields[1]).second) {
                throw std::invalid_argument(
                    "duplicate capture-map metadata key: " + fields[0]);
            }
            metadata_order.push_back(fields[0].substr(1));
            continue;
        }
        if (!header_seen) {
            if (fields != expected_header) {
                throw std::invalid_argument(
                    "capture-map tabular header does not match the pinned schema");
            }
            header_seen = true;
            continue;
        }
        capture_spec spec = parse_capture_map_entry(fields, line_number);
        if (!ordinals.insert(spec.local_graph_ordinal).second) {
            throw std::invalid_argument(
                "duplicate capture-map local graph ordinal: " +
                std::to_string(spec.local_graph_ordinal));
        }
        result.captures.push_back(std::move(spec));
    }
    if (!input.eof()) {
        throw std::invalid_argument("failed reading capture map");
    }
    if (!header_seen || result.captures.empty()) {
        throw std::invalid_argument("capture map has no tabular entries");
    }
    const auto require_metadata = [&](const char * key) -> const std::string & {
        const auto found = metadata.find(key);
        if (found == metadata.end() || found->second.empty()) {
            throw std::invalid_argument(
                "capture map is missing metadata key #" + std::string(key));
        }
        return found->second;
    };
    if (require_metadata("schema") !=
        "rankbounds-k2-backend-capture-map-v1") {
        throw std::invalid_argument("unsupported capture-map schema");
    }
    result.graph_node_count = parse_u64(
        require_metadata("graph_node_count"),
        "capture-map graph_node_count");
    if (result.graph_node_count == 0) {
        throw std::invalid_argument("capture-map graph_node_count must be positive");
    }
    result.capture_graph_sha256 = lower_ascii(
        require_metadata("graph_sha256"));
    if (!is_sha256(result.capture_graph_sha256)) {
        throw std::invalid_argument("capture-map graph_sha256 is invalid");
    }
    if (lower_ascii(require_metadata("model_sha256")) !=
        result.expected_model_sha256) {
        throw std::invalid_argument(
            "capture-map model SHA differs from --expected-model-sha256");
    }
    if (require_metadata("llama_cpp_commit") != RANKTRACE_LLAMA_COMMIT) {
        throw std::invalid_argument(
            "capture-map llama.cpp commit differs from the pinned backend");
    }
    for (const capture_spec & spec : result.captures) {
        if (spec.local_graph_ordinal >= result.graph_node_count) {
            throw std::invalid_argument(
                "capture-map ordinal lies outside graph_node_count: " +
                std::to_string(spec.local_graph_ordinal));
        }
    }
    std::map<std::string, std::uint64_t> name_multiplicities;
    for (const capture_spec & spec : result.captures) {
        ++name_multiplicities[spec.tensor_name];
    }
    for (const capture_spec & spec : result.captures) {
        if (name_multiplicities.at(spec.tensor_name) !=
            spec.expected_name_multiplicity) {
            throw std::invalid_argument(
                "capture-map expected name multiplicity is inconsistent for '" +
                spec.tensor_name + "'");
        }
    }
    std::map<std::string, std::uint64_t> retained_role_counts;
    for (const capture_spec & spec : result.captures) {
        if (spec.semantic_role != "raw" &&
            !is_retained_equivalence_role(spec.semantic_role)) {
            throw std::invalid_argument(
                "capture map contains an unsupported non-raw retained role: " +
                spec.semantic_role);
        }
        if (is_retained_equivalence_role(spec.semantic_role)) {
            ++retained_role_counts[spec.semantic_role];
        }
    }
    for (const char * role : RETAINED_EQUIVALENCE_ROLES) {
        if (retained_role_counts[role] != 1) {
            throw std::invalid_argument(
                "capture map must contain exactly one retained-equivalence role '" +
                std::string(role) + "'");
        }
    }
    result.replay_input_contract = parse_replay_input_contract(
        metadata, metadata_order, result.captures);
}

run_mode parse_mode(const std::string & value) {
    if (value == "disabled") {
        return run_mode::callback_disabled;
    }
    if (value == "enumerate") {
        return run_mode::enumerate;
    }
    if (value == "capture") {
        return run_mode::capture;
    }
    throw std::invalid_argument(
        "--mode must be one of: disabled, enumerate, capture");
}

const char * mode_name(run_mode mode) {
    switch (mode) {
        case run_mode::callback_disabled: return "disabled";
        case run_mode::enumerate:         return "enumerate";
        case run_mode::capture:           return "capture";
    }
    return "unknown";
}

void print_help(const char * executable) {
    std::cout
        << "llama-ranktrace-k2: strict low-memory ggml graph enumerator/raw tensor capture\n\n"
        << "Pinned llama.cpp commit: " << RANKTRACE_LLAMA_COMMIT << "\n"
        << "Callback API: llama_context_params.cb_eval / "
           "ggml_backend_sched_eval_callback\n\n"
        << "Usage:\n"
        << "  " << executable << " --mode MODE --model MODEL.gguf --output DIR [options]\n\n"
        << "Modes:\n"
        << "  disabled   No cb_eval installed. With --capture-map, independently retains\n"
        << "             and copies the six equivalence boundaries after full-graph sync.\n"
        << "  enumerate  Installs cb_eval, logs graph metadata, and returns false for every\n"
        << "             ask=true call. No graph tensor is forced to materialize for logging.\n"
        << "  capture    Installs cb_eval and selects only ordinal-qualified identities\n"
        << "             frozen from a fresh enumeration in --capture-map.\n\n"
        << "Inputs (teacher forcing only; no free generation):\n"
        << "  -m, --model PATH             Authoritative GGUF path (opened read-only/mmap).\n"
        << "  --prompt TEXT                Prefix text evaluated with capture inactive.\n"
        << "  --prompt-file PATH           Read prefix text from PATH.\n"
        << "  --teacher-text TEXT          Continuation evaluated one committed token/call.\n"
        << "  --continuation TEXT          Alias for --teacher-text.\n"
        << "  --teacher-file PATH          Read continuation text from PATH.\n"
        << "  --teacher-token-id ID        Exact committed token ID; repeatable. Cannot be\n"
        << "                               combined with teacher text/file.\n"
        << "  --capture-token-offset N     Replay N teacher tokens with capture inactive,\n"
        << "                               then begin committed capture (resume support).\n"
        << "  --max-committed-tokens N     Stop after N teacher tokens (default: all).\n\n"
        << "Capture selection:\n"
        << "  --capture-map PATH           Frozen TSV map containing local graph ordinal,\n"
        << "                               exact name/op/dtype/shape/strides/source hash,\n"
        << "                               semantic role, and expected multiplicity.\n"
        << "                               Required by capture mode and by a disabled retained\n"
        << "                               reference run. Name-only selection is unsupported.\n"
        << "  Roles are lower-case identifiers frozen in the audited capture map.\n\n"
        << "Isolation and memory controls:\n"
        << "  -o, --output DIR             New or empty output directory. Final files are\n"
        << "                               atomically renamed from .partial after success.\n"
        << "  --queue-items N              Bounded writer queue record count (default 128).\n"
        << "  --queue-bytes N              Bounded queued bytes (default 268435456).\n"
        << "  --max-tensor-bytes N         Refuse a selected tensor above N bytes\n"
        << "                               (default 67108864).\n"
        << "  --min-system-available-bytes N\n"
        << "                               Stop cleanly before the next committed token if\n"
        << "                               system available RAM is below N (default\n"
        << "                               4294967296).\n"
        << "  -t, --threads N              CPU worker threads.\n"
        << "  -c, --ctx-size N             Initial context allocation (default 256; raised\n"
        << "                               only when required by the supplied sequence).\n\n"
        << "Provenance:\n"
        << "  --expected-model-sha256 HEX  Hash required before model load; defaults to the\n"
        << "                               experiment's authoritative Qwen hash.\n"
        << "  --skip-model-hash            Diagnostic-only escape hatch; output manifest is\n"
        << "                               marked unverified and is not scientific evidence.\n"
        << "  --enforce-q8-avx2-contract   Require --threads 1; force and verify RN-even\n"
        << "                               MXCSR with FTZ=0 and DAZ=0; record the pinned\n"
        << "                               Q8_0 x Q8_0 AVX2/FMA arithmetic contract.\n"
        << "  --sample-id TEXT\n"
        << "  --sequence-id TEXT\n"
        << "  --prompt-domain TEXT\n\n"
        << "Calibration output:\n"
        << "  --write-final-logits         Append raw F32 final logits plus per-token\n"
        << "                               offsets/SHA-256. Default output keeps hashes only.\n\n"
        << "Other:\n"
        << "  --self-test                  Run internal SHA/parser tests without a model.\n"
        << "  --version\n"
        << "  -h, --help\n\n"
        << "Fixed backend policy: CPU only, n_gpu_layers=0, mmap enabled, mlock disabled,\n"
        << "warmup absent/disabled, batch=1, ubatch=1, K/Q/V offload disabled, op offload\n"
        << "disabled, and Flash Attention disabled.\n";
}

options parse_options(int argc, char ** argv) {
    options result;

    auto require_value = [&](int & index, const char * option_name) -> std::string {
        if (index + 1 >= argc) {
            throw std::invalid_argument(
                std::string(option_name) + " requires a value");
        }
        return argv[++index];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "-h" || argument == "--help") {
            result.show_help = true;
        } else if (argument == "--version") {
            result.show_version = true;
        } else if (argument == "--self-test") {
            result.self_test = true;
        } else if (argument == "--mode") {
            result.mode = parse_mode(require_value(i, "--mode"));
        } else if (argument == "-m" || argument == "--model") {
            result.model_path = require_value(i, "--model");
        } else if (argument == "-o" || argument == "--output") {
            result.output_directory = require_value(i, "--output");
        } else if (argument == "--prompt") {
            result.prompt = require_value(i, "--prompt");
        } else if (argument == "--prompt-file") {
            result.prompt_file = require_value(i, "--prompt-file");
        } else if (argument == "--teacher-text" || argument == "--continuation") {
            result.teacher_text = require_value(i, argument.c_str());
        } else if (argument == "--teacher-file") {
            result.teacher_file = require_value(i, "--teacher-file");
        } else if (argument == "--teacher-token-id") {
            const int token = parse_int(
                require_value(i, "--teacher-token-id"), "--teacher-token-id");
            if (token < 0) {
                throw std::invalid_argument("--teacher-token-id cannot be negative");
            }
            result.teacher_token_ids.push_back(static_cast<llama_token>(token));
        } else if (argument == "--max-committed-tokens") {
            result.max_committed_tokens = parse_int(
                require_value(i, "--max-committed-tokens"),
                "--max-committed-tokens");
            if (result.max_committed_tokens < 0) {
                throw std::invalid_argument(
                    "--max-committed-tokens cannot be negative");
            }
        } else if (argument == "--capture-token-offset") {
            result.capture_token_offset = static_cast<std::size_t>(
                parse_u64(
                    require_value(i, "--capture-token-offset"),
                    "--capture-token-offset"));
        } else if (argument == "--capture-map") {
            result.capture_map_path = require_value(i, "--capture-map");
        } else if (argument == "--queue-items") {
            result.queue_items = static_cast<std::size_t>(
                parse_u64(require_value(i, "--queue-items"), "--queue-items"));
        } else if (argument == "--queue-bytes") {
            result.queue_bytes = static_cast<std::size_t>(
                parse_u64(require_value(i, "--queue-bytes"), "--queue-bytes"));
        } else if (argument == "--max-tensor-bytes") {
            result.max_tensor_bytes = static_cast<std::size_t>(
                parse_u64(
                    require_value(i, "--max-tensor-bytes"),
                    "--max-tensor-bytes"));
        } else if (argument == "--min-system-available-bytes") {
            result.min_system_available_bytes =
                parse_u64(
                    require_value(i, "--min-system-available-bytes"),
                    "--min-system-available-bytes");
        } else if (argument == "-t" || argument == "--threads") {
            result.threads = parse_int(
                require_value(i, "--threads"), "--threads");
        } else if (argument == "-c" || argument == "--ctx-size") {
            const std::uint64_t value =
                parse_u64(require_value(i, "--ctx-size"), "--ctx-size");
            if (value > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--ctx-size is too large");
            }
            result.context_size = static_cast<std::uint32_t>(value);
        } else if (argument == "--expected-model-sha256") {
            result.expected_model_sha256 =
                lower_ascii(require_value(i, "--expected-model-sha256"));
        } else if (argument == "--skip-model-hash") {
            result.skip_model_hash = true;
        } else if (argument == "--enforce-q8-avx2-contract") {
            result.enforce_q8_avx2_contract = true;
        } else if (argument == "--sample-id") {
            result.sample_id = require_value(i, "--sample-id");
        } else if (argument == "--sequence-id") {
            result.sequence_id = require_value(i, "--sequence-id");
        } else if (argument == "--prompt-domain") {
            result.prompt_domain = require_value(i, "--prompt-domain");
        } else if (argument == "--write-final-logits") {
            result.write_final_logits = true;
        } else {
            throw std::invalid_argument("unknown argument: " + argument);
        }
    }

    if (result.show_help || result.show_version || result.self_test) {
        return result;
    }
    if (result.model_path.empty()) {
        throw std::invalid_argument("--model is required");
    }
    if (result.output_directory.empty()) {
        throw std::invalid_argument("--output is required");
    }
    if (!result.prompt.empty() && !result.prompt_file.empty()) {
        throw std::invalid_argument("--prompt and --prompt-file are mutually exclusive");
    }
    if (!result.teacher_text.empty() && !result.teacher_file.empty()) {
        throw std::invalid_argument(
            "--teacher-text/--continuation and --teacher-file are mutually exclusive");
    }
    if (!result.teacher_token_ids.empty() &&
        (!result.teacher_text.empty() || !result.teacher_file.empty())) {
        throw std::invalid_argument(
            "--teacher-token-id cannot be combined with teacher text/file");
    }
    if (result.teacher_token_ids.empty() &&
        result.teacher_text.empty() &&
        result.teacher_file.empty()) {
        throw std::invalid_argument(
            "teacher-forced input is required (--teacher-text, --teacher-file, "
            "or --teacher-token-id)");
    }
    if (result.mode == run_mode::capture ||
        result.mode == run_mode::callback_disabled) {
        load_capture_map(result);
    }
    if (result.mode == run_mode::enumerate && !result.capture_map_path.empty()) {
        throw std::invalid_argument(
            "--capture-map is not valid with --mode enumerate");
    }
    if (result.queue_items == 0 ||
        result.queue_bytes == 0 ||
        result.max_tensor_bytes == 0) {
        throw std::invalid_argument("queue and tensor byte limits must be positive");
    }
    if (result.max_tensor_bytes + 4096 > result.queue_bytes) {
        throw std::invalid_argument(
            "--queue-bytes must exceed --max-tensor-bytes by at least 4096");
    }
    if (result.threads != 1) {
        throw std::invalid_argument(
            "the K=2 trace backend requires --threads 1 because MXCSR is thread-local");
    }
    if (!result.enforce_q8_avx2_contract) {
        throw std::invalid_argument(
            "the K=2 trace backend requires --enforce-q8-avx2-contract");
    }
    if (result.enforce_q8_avx2_contract && result.skip_model_hash) {
        throw std::invalid_argument(
            "--enforce-q8-avx2-contract cannot be combined with "
            "--skip-model-hash");
    }
    if (result.context_size == 0) {
        throw std::invalid_argument("--ctx-size must be positive");
    }
    if (!is_sha256(result.expected_model_sha256)) {
        throw std::invalid_argument(
            "--expected-model-sha256 must contain exactly 64 hexadecimal digits");
    }

    return result;
}

std::optional<int> parse_decimal_at(
    const std::string & value,
    std::size_t position) {
    if (position >= value.size() ||
        !std::isdigit(static_cast<unsigned char>(value[position]))) {
        return std::nullopt;
    }
    std::uint64_t parsed = 0;
    while (position < value.size() &&
           std::isdigit(static_cast<unsigned char>(value[position]))) {
        parsed = parsed * 10U +
            static_cast<unsigned>(value[position] - '0');
        if (parsed > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            return std::nullopt;
        }
        ++position;
    }
    return static_cast<int>(parsed);
}

std::optional<int> infer_layer(
    const std::string & name,
    std::string & association) {
    // At this pinned commit graph_get_cb() names layer-associated nodes
    // "<semantic-name>-<layer>". The other patterns are metadata-only fallbacks
    // for source tensors and do not select capture tensors.
    const std::size_t dash = name.rfind('-');
    if (dash != std::string::npos && dash + 1 < name.size()) {
        const auto parsed = parse_decimal_at(name, dash + 1);
        if (parsed.has_value()) {
            const std::string suffix = name.substr(dash + 1);
            if (std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) {
                    return std::isdigit(c) != 0;
                })) {
                association = "tensor_name_layer_suffix";
                return parsed;
            }
        }
    }

    static const std::array<const char *, 3> patterns = {
        "blk.", "layer.", "layers.",
    };
    for (const char * pattern : patterns) {
        const std::size_t found = name.find(pattern);
        if (found != std::string::npos) {
            const auto parsed = parse_decimal_at(name, found + std::strlen(pattern));
            if (parsed.has_value()) {
                association = "tensor_name_layer_component";
                return parsed;
            }
        }
    }
    association = "unknown";
    return std::nullopt;
}

source_snapshot make_source_snapshot(const ggml_tensor * tensor) {
    source_snapshot result;
    result.name = tensor->name;
    result.operation = ggml_op_name(tensor->op);
    result.dtype = ggml_type_name(tensor->type);
    for (int dimension = 0; dimension < 4; ++dimension) {
        result.shape[dimension] = tensor->ne[dimension];
        result.strides[dimension] =
            static_cast<std::uint64_t>(tensor->nb[dimension]);
    }
    return result;
}

tensor_snapshot make_tensor_snapshot(
    const ggml_tensor * tensor,
    std::uint64_t ask_ordinal) {
    tensor_snapshot result;
    result.callback_ask_ordinal = ask_ordinal;
    result.name = tensor->name;
    result.operation = ggml_op_name(tensor->op);
    result.operation_description = ggml_op_desc(tensor);
    result.dtype = ggml_type_name(tensor->type);
    for (int dimension = 0; dimension < 4; ++dimension) {
        result.shape[dimension] = tensor->ne[dimension];
        result.strides[dimension] =
            static_cast<std::uint64_t>(tensor->nb[dimension]);
    }
    result.byte_count = static_cast<std::int64_t>(ggml_nbytes(tensor));
    result.flags = tensor->flags;
    result.contiguous = ggml_is_contiguous(tensor);
    result.contiguous_rows = ggml_is_contiguous_rows(tensor);
    result.is_view = ggml_is_view(tensor);

    std::string association;
    const auto layer = infer_layer(result.name, association);
    if (layer.has_value()) {
        result.layer = *layer;
        result.layer_association = association;
    }

    for (int index = 0; index < GGML_MAX_SRC; ++index) {
        if (tensor->src[index] == nullptr) {
            continue;
        }
        result.sources.push_back(make_source_snapshot(tensor->src[index]));
        if (result.layer < 0) {
            const std::string source_name = tensor->src[index]->name;
            const auto source_layer = infer_layer(source_name, association);
            if (source_layer.has_value()) {
                result.layer = *source_layer;
                result.layer_association = "source_" + association;
            }
        }
    }

    const std::string operation_lower =
        lower_ascii(result.operation + " " + result.operation_description);
    if (tensor->op == GGML_OP_MUL_MAT_ID) {
        result.graph_composite_or_fused_candidate = true;
        result.fusion_classification = "routed_mul_mat_id_graph_op";
    } else if (tensor->op == GGML_OP_FLASH_ATTN_EXT) {
        result.graph_composite_or_fused_candidate = true;
        result.fusion_classification = "flash_attention_graph_op";
    } else if (
        tensor->op == GGML_OP_SSM_CONV ||
        tensor->op == GGML_OP_SSM_SCAN ||
        operation_lower.find("swiglu") != std::string::npos ||
        operation_lower.find("geglu") != std::string::npos ||
        operation_lower.find("reglu") != std::string::npos) {
        result.graph_composite_or_fused_candidate = true;
        result.fusion_classification = "composite_graph_op";
    }

    return result;
}

std::string canonical_source_identity(
    const std::vector<source_snapshot> & sources) {
    std::ostringstream output;
    output << "ranktrace-source-identity-v1\n";
    for (const source_snapshot & source : sources) {
        output
            << source.name.size() << ':' << source.name
            << source.operation.size() << ':' << source.operation
            << source.dtype.size() << ':' << source.dtype
            << '|';
        for (const std::int64_t value : source.shape) {
            output << value << ',';
        }
        output << '|';
        for (const std::uint64_t value : source.strides) {
            output << value << ',';
        }
        output << '\n';
    }
    return output.str();
}

std::string source_identity_sha256(
    const std::vector<source_snapshot> & sources) {
    const std::string canonical = canonical_source_identity(sources);
    return sha256_bytes(canonical.data(), canonical.size());
}

std::string graph_identity_sha256(
    const tensor_snapshot & observed,
    std::uint64_t local_graph_ordinal) {
    std::ostringstream canonical;
    canonical
        << "ranktrace-graph-identity-v1\n"
        << local_graph_ordinal << '\n'
        << observed.name.size() << ':' << observed.name
        << observed.operation.size() << ':' << observed.operation
        << observed.dtype.size() << ':' << observed.dtype
        << '|';
    for (const std::int64_t value : observed.shape) {
        canonical << value << ',';
    }
    canonical << '|';
    for (const std::uint64_t value : observed.strides) {
        canonical << value << ',';
    }
    canonical
        << '|' << source_identity_sha256(observed.sources)
        << '|' << observed.byte_count << '|';
    if (observed.layer < 0) {
        canonical << "None";
    } else {
        canonical << observed.layer;
    }
    canonical << '\n';
    const std::string value = canonical.str();
    return sha256_bytes(value.data(), value.size());
}

std::string replay_source_mismatch(
    const replay_tensor_input_spec & expected,
    const ggml_tensor * observed) {
    if (observed == nullptr) {
        return "source tensor is null";
    }
    const source_snapshot source = make_source_snapshot(observed);
    if (source.name != expected.source.name) {
        return "source name expected='" + expected.source.name +
            "' observed='" + source.name + "'";
    }
    if (source.operation != expected.source.operation) {
        return "source operation expected='" + expected.source.operation +
            "' observed='" + source.operation + "'";
    }
    if (source.dtype != expected.source.dtype) {
        return "source dtype expected='" + expected.source.dtype +
            "' observed='" + source.dtype + "'";
    }
    if (source.shape != expected.source.shape) {
        return "source shape differs from the frozen replay-input map";
    }
    if (source.strides != expected.source.strides) {
        return "source byte strides differ from the frozen replay-input map";
    }
    const std::uint64_t byte_count =
        static_cast<std::uint64_t>(ggml_nbytes(observed));
    if (byte_count != expected.source_byte_count) {
        return "source byte count expected=" +
            std::to_string(expected.source_byte_count) + " observed=" +
            std::to_string(byte_count);
    }
    const std::string identity =
        replay_singleton_source_identity_sha256(source);
    if (identity != expected.source_identity_sha256) {
        return "source identity SHA-256 expected=" +
            expected.source_identity_sha256 + " observed=" + identity;
    }
    return {};
}

tensor_snapshot replay_source_snapshot(const ggml_tensor * tensor) {
    tensor_snapshot result;
    const source_snapshot source = make_source_snapshot(tensor);
    result.name = source.name;
    result.operation = source.operation;
    result.dtype = source.dtype;
    result.shape = source.shape;
    result.strides = source.strides;
    result.byte_count = static_cast<std::int64_t>(ggml_nbytes(tensor));
    result.contiguous = ggml_is_contiguous(tensor);
    result.contiguous_rows = ggml_is_contiguous_rows(tensor);
    result.is_view = ggml_is_view(tensor);
    return result;
}

void set_callback_error(callback_state & state, const std::string & message);

bool enqueue_replay_input(
    callback_state & state,
    const std::string & semantic_role,
    const std::string & record_kind,
    const std::vector<replay_consumer_identity> & consumers,
    int source_index,
    const std::string & source_identity,
    const std::string & encoding,
    const std::string & definition,
    std::int64_t attention_kv_extent,
    tensor_snapshot source,
    std::vector<std::uint8_t> payload) {
    if (state.replay_input_writer == nullptr) {
        set_callback_error(state, "replay-input writer is not configured");
        return false;
    }
    if (state.replay_roles_seen_this_token.count(semantic_role) != 0) {
        set_callback_error(
            state,
            "duplicate replay-input semantic role in one token: " +
                semantic_role);
        return false;
    }
    write_item item;
    item.tensor = std::move(source);
    item.context = state.current_context;
    item.semantic_role = semantic_role;
    item.payload = std::move(payload);
    item.record_kind = record_kind;
    item.replay_consumers = consumers;
    item.replay_source_index = source_index;
    item.replay_source_identity_sha256 = source_identity;
    item.replay_encoding = encoding;
    item.replay_definition = definition;
    item.replay_attention_kv_extent = attention_kv_extent;
    item.graph_sha256 = state.graph_sha256;
    item.capture_map_sha256 = state.capture_map_sha256;
    std::string error;
    if (!state.replay_input_writer->enqueue(std::move(item), error)) {
        set_callback_error(
            state, "replay-input writer enqueue failed: " + error);
        return false;
    }
    state.replay_roles_seen_this_token.insert(semantic_role);
    ++state.replay_input_counts[semantic_role];
    return true;
}

bool capture_replay_input_at_ask(
    callback_state & state,
    ggml_tensor * consumer,
    std::uint64_t local_graph_ordinal) {
    const replay_tensor_input_spec * matched_input = nullptr;
    std::size_t matched_consumer_index = 0;
    for (const replay_tensor_input_spec & input :
         state.replay_input_contract.tensor_inputs) {
        for (std::size_t index = 0; index < input.consumers.size(); ++index) {
            if (input.consumers[index].local_graph_ordinal ==
                local_graph_ordinal) {
                if (matched_input != nullptr) {
                    set_callback_error(
                        state,
                        "replay-input consumer ordinal maps to multiple roles: " +
                            std::to_string(local_graph_ordinal));
                    return false;
                }
                matched_input = &input;
                matched_consumer_index = index;
            }
        }
    }
    if (matched_input == nullptr) {
        return true;
    }
    if (!state.replay_token_active) {
        set_callback_error(
            state,
            "replay-input consumer observed outside an active committed token");
        return false;
    }
    if (!state.replay_consumers_seen_this_token.insert(
             local_graph_ordinal).second) {
        set_callback_error(
            state,
            "duplicate replay-input consumer ordinal in one token: " +
                std::to_string(local_graph_ordinal));
        return false;
    }

    const tensor_snapshot consumer_snapshot =
        make_tensor_snapshot(consumer, local_graph_ordinal);
    const replay_consumer_identity & expected_consumer =
        matched_input->consumers[matched_consumer_index];
    const std::string observed_consumer_identity =
        graph_identity_sha256(consumer_snapshot, local_graph_ordinal);
    if (observed_consumer_identity !=
        expected_consumer.graph_identity_sha256) {
        set_callback_error(
            state,
            "replay-input consumer graph identity mismatch at ordinal " +
                std::to_string(local_graph_ordinal) + ": expected=" +
                expected_consumer.graph_identity_sha256 + " observed=" +
                observed_consumer_identity);
        return false;
    }
    if (matched_input->source_index < 0 ||
        matched_input->source_index >= GGML_MAX_SRC) {
        set_callback_error(state, "invalid frozen replay source index");
        return false;
    }
    ggml_tensor * source = consumer->src[matched_input->source_index];
    const std::string mismatch = replay_source_mismatch(*matched_input, source);
    if (!mismatch.empty()) {
        set_callback_error(
            state,
            "replay-input source mismatch for role '" +
                matched_input->semantic_role + "' at consumer ordinal " +
                std::to_string(local_graph_ordinal) + ": " + mismatch);
        return false;
    }
    if (matched_input->source_byte_count != 0 &&
        (source->buffer == nullptr || source->data == nullptr)) {
        set_callback_error(
            state,
            "replay-input source has no materialized backend buffer for role '" +
                matched_input->semantic_role + "'");
        return false;
    }
    std::vector<std::uint8_t> payload(
        static_cast<std::size_t>(matched_input->source_byte_count));
    if (!payload.empty()) {
        ggml_backend_tensor_get(source, payload.data(), 0, payload.size());
    }
    const tensor_snapshot source_snapshot = replay_source_snapshot(source);

    if (matched_input->semantic_role == "rope_position_input") {
        ++state.rope_source_read_count;
        if (matched_consumer_index == 0) {
            if (!state.pending_rope_payload.empty()) {
                set_callback_error(
                    state,
                    "first ROPE replay source was observed more than once");
                return false;
            }
            state.pending_rope_payload = std::move(payload);
            state.pending_rope_source = source_snapshot;
            return true;
        }
        if (matched_consumer_index != 1 ||
            state.pending_rope_payload.empty()) {
            set_callback_error(
                state,
                "ROPE verifier source arrived without the primary ROPE source");
            return false;
        }
        if (state.pending_rope_source.name != source_snapshot.name ||
            state.pending_rope_source.operation != source_snapshot.operation ||
            state.pending_rope_source.dtype != source_snapshot.dtype ||
            state.pending_rope_source.shape != source_snapshot.shape ||
            state.pending_rope_source.strides != source_snapshot.strides ||
            state.pending_rope_source.byte_count != source_snapshot.byte_count ||
            state.pending_rope_payload != payload) {
            set_callback_error(
                state,
                "the two independently read ROPE replay sources are not identical");
            return false;
        }
        ++state.rope_equality_check_count;
        state.verified_rope_payload = state.pending_rope_payload;
        if (!enqueue_replay_input(
                state,
                matched_input->semantic_role,
                "tensor_graph_input",
                matched_input->consumers,
                matched_input->source_index,
                matched_input->source_identity_sha256,
                matched_input->encoding,
                {},
                static_cast<std::int64_t>(
                    state.replay_input_contract.context_attention_kv_extent),
                state.pending_rope_source,
                std::move(state.pending_rope_payload))) {
            return false;
        }
        state.pending_rope_payload.clear();
        state.pending_rope_source = tensor_snapshot{};
        return true;
    }

    return enqueue_replay_input(
        state,
        matched_input->semantic_role,
        "tensor_graph_input",
        matched_input->consumers,
        matched_input->source_index,
        matched_input->source_identity_sha256,
        matched_input->encoding,
        {},
        static_cast<std::int64_t>(
            state.replay_input_contract.context_attention_kv_extent),
        source_snapshot,
        std::move(payload));
}

std::int32_t decode_little_endian_i32(const std::uint8_t * bytes) {
    const std::uint32_t value =
        static_cast<std::uint32_t>(bytes[0]) |
        (static_cast<std::uint32_t>(bytes[1]) << 8U) |
        (static_cast<std::uint32_t>(bytes[2]) << 16U) |
        (static_cast<std::uint32_t>(bytes[3]) << 24U);
    std::int32_t result = 0;
    static_assert(sizeof(result) == sizeof(value), "i32 size differs");
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

std::vector<std::uint8_t> encode_little_endian_i64(std::int64_t value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "i64 size differs");
    std::memcpy(&bits, &value, sizeof(bits));
    std::vector<std::uint8_t> result(8);
    for (std::size_t index = 0; index < result.size(); ++index) {
        result[index] = static_cast<std::uint8_t>(
            (bits >> (8U * index)) & 0xffU);
    }
    return result;
}

bool begin_replay_input_token(callback_state & state) {
    if (state.mode != run_mode::capture) {
        return true;
    }
    if (state.replay_token_active || state.pending_tensor != nullptr ||
        !state.pending_rope_payload.empty()) {
        set_callback_error(
            state,
            "previous token left incomplete callback/replay-input state");
        return false;
    }
    state.replay_roles_seen_this_token.clear();
    state.replay_consumers_seen_this_token.clear();
    state.verified_rope_payload.clear();
    state.pending_rope_source = tensor_snapshot{};
    state.replay_token_active = true;
    return true;
}

bool finalize_replay_input_token(callback_state & state) {
    if (state.mode != run_mode::capture) {
        return true;
    }
    if (!state.replay_token_active) {
        set_callback_error(state, "no active replay-input token to finalize");
        return false;
    }
    if (state.pending_tensor != nullptr || !state.pending_rope_payload.empty()) {
        set_callback_error(
            state,
            "token ended with an incomplete callback or ROPE replay-input read");
        return false;
    }
    for (const replay_tensor_input_spec & input :
         state.replay_input_contract.tensor_inputs) {
        if (state.replay_roles_seen_this_token.count(input.semantic_role) != 1) {
            set_callback_error(
                state,
                "missing replay-input role before context finalization: " +
                    input.semantic_role);
            return false;
        }
        for (const replay_consumer_identity & consumer : input.consumers) {
            if (state.replay_consumers_seen_this_token.count(
                    consumer.local_graph_ordinal) != 1) {
                set_callback_error(
                    state,
                    "missing replay-input consumer ordinal " +
                        std::to_string(consumer.local_graph_ordinal));
                return false;
            }
        }
    }
    for (const replay_consumer_identity & consumer :
         state.replay_input_contract.context_consumers) {
        if (state.replay_consumers_seen_this_token.count(
                consumer.local_graph_ordinal) != 1) {
            set_callback_error(
                state,
                "context replay consumer was not authenticated in this token: " +
                    std::to_string(consumer.local_graph_ordinal));
            return false;
        }
    }
    if (state.current_context.absolute_position < 0 ||
        state.current_context.context_length !=
            state.current_context.absolute_position + 1 ||
        static_cast<std::uint64_t>(state.current_context.context_length) >
            state.replay_input_contract.context_attention_kv_extent) {
        set_callback_error(
            state,
            "logical context length is not absolute_position + 1 or exceeds "
            "the frozen attention KV extent");
        return false;
    }
    if (state.verified_rope_payload.size() != 4U * sizeof(std::int32_t)) {
        set_callback_error(state, "verified ROPE replay payload is not 16 bytes");
        return false;
    }
    const std::int64_t position = state.current_context.absolute_position;
    for (std::size_t index = 0; index < 4; ++index) {
        const std::int32_t observed = decode_little_endian_i32(
            state.verified_rope_payload.data() + index * sizeof(std::int32_t));
        const std::int64_t expected = index < 3 ? position : 0;
        if (static_cast<std::int64_t>(observed) != expected) {
            set_callback_error(
                state,
                "ROPE/context cross-check failed at coordinate " +
                    std::to_string(index) + ": expected=" +
                    std::to_string(expected) + " observed=" +
                    std::to_string(observed));
            return false;
        }
    }
    tensor_snapshot context_source;
    context_source.name = state.replay_input_contract.context_source.name;
    context_source.operation = state.replay_input_contract.context_source.operation;
    context_source.dtype = state.replay_input_contract.context_source.dtype;
    context_source.shape = state.replay_input_contract.context_source.shape;
    context_source.strides = state.replay_input_contract.context_source.strides;
    context_source.byte_count = static_cast<std::int64_t>(
        state.replay_input_contract.context_byte_count);
    if (!enqueue_replay_input(
            state,
            "context_length",
            "context_scalar",
            state.replay_input_contract.context_consumers,
            -1,
            {},
            state.replay_input_contract.context_encoding,
            state.replay_input_contract.context_definition,
            static_cast<std::int64_t>(
                state.replay_input_contract.context_attention_kv_extent),
            std::move(context_source),
            encode_little_endian_i64(state.current_context.context_length))) {
        return false;
    }
    ++state.context_cross_check_count;
    if (state.replay_roles_seen_this_token.size() !=
        state.replay_input_contract.records_per_token) {
        set_callback_error(
            state,
            "replay-input per-token record multiplicity differs after finalization");
        return false;
    }
    state.replay_token_active = false;
    state.verified_rope_payload.clear();
    return true;
}

std::string capture_identity_mismatch(
    const capture_spec & expected,
    const tensor_snapshot & observed) {
    if (observed.name != expected.tensor_name) {
        return "name expected='" + expected.tensor_name +
            "' observed='" + observed.name + "'";
    }
    if (observed.operation != expected.operation) {
        return "operation expected='" + expected.operation +
            "' observed='" + observed.operation + "'";
    }
    if (observed.dtype != expected.dtype) {
        return "dtype expected='" + expected.dtype +
            "' observed='" + observed.dtype + "'";
    }
    if (observed.shape != expected.shape) {
        return "shape differs from frozen enumeration";
    }
    if (observed.strides != expected.strides) {
        return "byte strides differ from frozen enumeration";
    }
    const std::string observed_sources =
        source_identity_sha256(observed.sources);
    if (observed_sources != expected.sources_identity_sha256) {
        return "source identity SHA-256 expected=" +
            expected.sources_identity_sha256 + " observed=" + observed_sources;
    }
    return {};
}

void set_callback_error(callback_state & state, const std::string & message) {
    if (state.fatal_error.empty()) {
        state.fatal_error = message;
    }
}

bool evaluation_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & state = *static_cast<callback_state *>(user_data);
    if (!state.active || !state.fatal_error.empty()) {
        return false;
    }

    try {
        if (ask) {
            const std::uint64_t ordinal = state.next_ask_ordinal++;
            if (state.mode == run_mode::enumerate) {
                write_item item;
                item.tensor = make_tensor_snapshot(tensor, ordinal);
                std::string error;
                if (!state.writer->enqueue(std::move(item), error)) {
                    set_callback_error(
                        state, "graph metadata writer enqueue failed: " + error);
                }
                // Strict ask-filter: enumeration never requests tensor data.
                return false;
            }

            if (state.graph_node_count == 0) {
                set_callback_error(
                    state, "ordinal capture requires a positive graph_node_count");
                return false;
            }
            const std::uint64_t local_ordinal =
                ordinal % state.graph_node_count;
            const auto found = state.capture_entries.find(local_ordinal);
            if (found == state.capture_entries.end()) {
                // Strict ordinal filter: no name-only, regex, glob, or heuristic path.
                return false;
            }
            const tensor_snapshot observed = make_tensor_snapshot(tensor, ordinal);
            const std::string mismatch =
                capture_identity_mismatch(found->second.spec, observed);
            if (!mismatch.empty()) {
                set_callback_error(
                    state,
                    "frozen capture identity mismatch at local ordinal " +
                    std::to_string(local_ordinal) + ": " + mismatch);
                return false;
            }
            if (state.mode == run_mode::capture &&
                !capture_replay_input_at_ask(
                    state, tensor, local_ordinal)) {
                return false;
            }
            if (state.pending_tensor != nullptr) {
                set_callback_error(
                    state, "a selected callback tensor is already pending");
                return false;
            }
            state.pending_tensor = tensor;
            state.pending_ordinal = ordinal;
            state.pending_local_ordinal = local_ordinal;
            state.pending_role = found->second.spec.semantic_role;
            return true;
        }

        if (state.mode != run_mode::capture ||
            tensor != state.pending_tensor) {
            set_callback_error(
                state,
                "cb_eval ask=false did not match the exact pending tensor");
            return false;
        }

        const std::size_t byte_count = ggml_nbytes(tensor);
        if (byte_count > state.max_tensor_bytes) {
            set_callback_error(
                state,
                "selected tensor '" + std::string(tensor->name) +
                "' exceeds --max-tensor-bytes (" +
                std::to_string(byte_count) + " > " +
                std::to_string(state.max_tensor_bytes) + ")");
            return false;
        }
        if (byte_count != 0 &&
            (tensor->buffer == nullptr || tensor->data == nullptr)) {
            set_callback_error(
                state,
                "selected tensor '" + std::string(tensor->name) +
                "' has no materialized backend buffer");
            return false;
        }

        write_item item;
        item.tensor = make_tensor_snapshot(tensor, state.pending_ordinal);
        item.context = state.current_context;
        item.semantic_role = state.pending_role;
        item.payload.resize(byte_count);

        // The copy completes into an owned vector before this callback returns,
        // so subsequent graph storage reuse cannot mutate the queued record.
        if (!item.payload.empty()) {
            ggml_backend_tensor_get(
                tensor, item.payload.data(), 0, item.payload.size());
        }

        std::string error;
        if (!state.writer->enqueue(std::move(item), error)) {
            set_callback_error(
                state, "capture writer enqueue failed: " + error);
            return false;
        }
        ++state.capture_entries.at(state.pending_local_ordinal).matched_count;
        state.pending_tensor = nullptr;
        state.pending_local_ordinal = 0;
        state.pending_role.clear();
        return true;
    } catch (const std::exception & exception) {
        set_callback_error(
            state, std::string("cb_eval exception: ") + exception.what());
        return false;
    } catch (...) {
        set_callback_error(state, "unknown cb_eval exception");
        return false;
    }
}

int32_t retained_output_callback(
    ggml_tensor * tensor,
    llama_retained_output_phase phase,
    int32_t graph_ordinal,
    int32_t graph_node_count,
    void * user_data) {
    auto & state = *static_cast<callback_state *>(user_data);
    if (!state.fatal_error.empty()) {
        return -1;
    }
    try {
        if (graph_ordinal < 0 || graph_node_count <= 0 ||
            graph_ordinal >= graph_node_count) {
            set_callback_error(
                state,
                "retained-output graph ordinal is outside the observed graph");
            return -1;
        }
        if (graph_ordinal == 0) {
            if (phase == LLAMA_RETAINED_OUTPUT_PHASE_RESERVE) {
                ++state.retained_reserve_graph_count;
            } else if (phase == LLAMA_RETAINED_OUTPUT_PHASE_SELECT) {
                ++state.retained_select_graph_count;
            }
        }

        if (phase == LLAMA_RETAINED_OUTPUT_PHASE_RESERVE) {
            capture_entry * stable_match = nullptr;
            for (auto & pair : state.capture_entries) {
                if (!is_retained_equivalence_role(pair.second.spec.semantic_role)) {
                    continue;
                }
                const capture_spec & spec = pair.second.spec;
                if (spec.tensor_name == tensor->name &&
                    spec.operation == ggml_op_name(tensor->op) &&
                    spec.dtype == ggml_type_name(tensor->type)) {
                    if (stable_match != nullptr) {
                        set_callback_error(
                            state,
                            "RESERVE retained-output stable identity is ambiguous");
                        return -1;
                    }
                    stable_match = &pair.second;
                    if (static_cast<std::uint64_t>(graph_node_count) ==
                            state.graph_node_count &&
                        pair.first != static_cast<std::uint64_t>(graph_ordinal)) {
                        set_callback_error(
                            state,
                            "RESERVE retained-output ordinal changed at fixed graph size");
                        return -1;
                    }
                }
            }
            // Reserve graphs may have n_tokens > 1. Shape, stride, and source
            // shapes are intentionally not compared here. Actual SELECT/COPY
            // below enforce the complete one-token frozen identity.
            return stable_match == nullptr ? 0 : 1;
        }

        if (static_cast<std::uint64_t>(graph_node_count) !=
            state.graph_node_count) {
            set_callback_error(
                state,
                "retained-output actual graph count differs from the frozen map");
            return -1;
        }
        const auto found = state.capture_entries.find(
            static_cast<std::uint64_t>(graph_ordinal));
        const bool should_retain =
            found != state.capture_entries.end() &&
            is_retained_equivalence_role(found->second.spec.semantic_role);

        if (phase == LLAMA_RETAINED_OUTPUT_PHASE_SELECT) {
            if (!should_retain) {
                return 0;
            }
            const tensor_snapshot observed = make_tensor_snapshot(
                tensor, static_cast<std::uint64_t>(graph_ordinal));
            const std::string mismatch =
                capture_identity_mismatch(found->second.spec, observed);
            if (!mismatch.empty()) {
                set_callback_error(
                    state,
                    "retained-output frozen identity mismatch at local ordinal " +
                    std::to_string(graph_ordinal) + ": " + mismatch);
                return -1;
            }
            return 1;
        }

        if (phase != LLAMA_RETAINED_OUTPUT_PHASE_COPY || !should_retain) {
            set_callback_error(
                state,
                "retained-output COPY visited a tensor not selected by the six-role map");
            return -1;
        }
        const tensor_snapshot local_observed = make_tensor_snapshot(
            tensor, static_cast<std::uint64_t>(graph_ordinal));
        const std::string mismatch =
            capture_identity_mismatch(found->second.spec, local_observed);
        if (!mismatch.empty()) {
            set_callback_error(
                state,
                "retained-output COPY identity mismatch at local ordinal " +
                std::to_string(graph_ordinal) + ": " + mismatch);
            return -1;
        }
        if (!state.retained_active) {
            return 0;
        }

        ++found->second.retained_postgraph_count;
        if (state.retained_writer == nullptr) {
            set_callback_error(state, "retained-output writer is unavailable");
            return -1;
        }
        const std::size_t byte_count = ggml_nbytes(tensor);
        if (byte_count == 0 || byte_count > state.max_tensor_bytes) {
            set_callback_error(
                state,
                "retained-output tensor has an invalid byte count at ordinal " +
                std::to_string(graph_ordinal));
            return -1;
        }
        if (tensor->buffer == nullptr || tensor->data == nullptr) {
            set_callback_error(
                state,
                "retained-output tensor has dangling or unmaterialized gallocr storage");
            return -1;
        }

        const std::uint64_t global_ordinal =
            state.retained_token_index * state.graph_node_count +
            static_cast<std::uint64_t>(graph_ordinal);
        write_item item;
        item.tensor = make_tensor_snapshot(tensor, global_ordinal);
        item.context = state.current_context;
        item.semantic_role = found->second.spec.semantic_role;
        item.payload.resize(byte_count);
        ggml_backend_tensor_get(
            tensor, item.payload.data(), 0, item.payload.size());

        std::string error;
        if (!state.retained_writer->enqueue(std::move(item), error)) {
            set_callback_error(
                state, "retained-output writer enqueue failed: " + error);
            return -1;
        }
        ++found->second.retained_copy_count;
        return 0;
    } catch (const std::exception & exception) {
        set_callback_error(
            state, std::string("retained-output exception: ") + exception.what());
        return -1;
    } catch (...) {
        set_callback_error(state, "unknown retained-output exception");
        return -1;
    }
}

std::vector<llama_token> tokenize(
    const llama_vocab * vocabulary,
    const std::string & text,
    bool add_special) {
    const int32_t required = llama_tokenize(
        vocabulary,
        text.data(),
        static_cast<int32_t>(text.size()),
        nullptr,
        0,
        add_special,
        true);
    if (required == 0) {
        return {};
    }
    const int32_t capacity = required < 0 ? -required : required;
    std::vector<llama_token> tokens(static_cast<std::size_t>(capacity));
    const int32_t written = llama_tokenize(
        vocabulary,
        text.data(),
        static_cast<int32_t>(text.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        add_special,
        true);
    if (written < 0) {
        throw std::runtime_error(
            "tokenizer required more capacity than its sizing call reported");
    }
    tokens.resize(static_cast<std::size_t>(written));
    return tokens;
}

std::string token_ids_json(const std::vector<llama_token> & tokens) {
    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        output << tokens[i];
    }
    output << ']';
    return output.str();
}

std::string strings_json(const std::vector<std::string> & values) {
    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        output << '"' << json_escape(values[i]) << '"';
    }
    output << ']';
    return output.str();
}

template<typename T, std::size_t N>
std::string fixed_array_json(const std::array<T, N> & values) {
    std::ostringstream output;
    output << '[';
    for (std::size_t index = 0; index < N; ++index) {
        if (index != 0) {
            output << ',';
        }
        output << values[index];
    }
    output << ']';
    return output.str();
}

std::string doubles_json(const std::vector<double> & values) {
    std::ostringstream output;
    output << '[' << std::setprecision(17);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        output << values[i];
    }
    output << ']';
    return output.str();
}

std::string raw_file_provenance_json(
    const fs::path & output_directory,
    run_mode mode,
    bool final_logits_written) {
    std::vector<std::string> names;
    if (mode == run_mode::enumerate) {
        names = {"graph.jsonl"};
    } else if (mode == run_mode::capture) {
        names = {
            "tensors.jsonl", "tensors.bin",
            "replay_inputs.jsonl", "replay_inputs.bin",
        };
    }
    if (mode == run_mode::capture ||
        mode == run_mode::callback_disabled) {
        names.push_back("retained_reference/tensors.jsonl");
        names.push_back("retained_reference/tensors.bin");
    }
    if (final_logits_written) {
        names.push_back("final_logits.jsonl");
        names.push_back("final_logits.f32");
    }

    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        const fs::path path = output_directory / names[i];
        std::error_code error;
        const std::uintmax_t byte_count = fs::file_size(path, error);
        if (error) {
            throw std::runtime_error(
                "cannot measure committed raw file " + path.string() + ": " +
                error.message());
        }
        output
            << "{\"path\":\"" << json_escape(names[i]) << '"'
            << ",\"bytes\":" << byte_count
            << ",\"sha256\":\"" << sha256_file(path) << "\"}";
    }
    output << ']';
    return output.str();
}

void require_no_partial_files(const fs::path & output_directory) {
    std::error_code error;
    for (fs::recursive_directory_iterator iterator(output_directory, error), end;
         iterator != end;
         iterator.increment(error)) {
        if (error) {
            throw std::runtime_error(
                "cannot audit committed output tree for partial files: " +
                error.message());
        }
        if (iterator->is_regular_file(error) &&
            iterator->path().extension() == ".partial") {
            throw std::runtime_error(
                "uncommitted partial output remains after writer finish: " +
                iterator->path().string());
        }
        if (error) {
            throw std::runtime_error(
                "cannot inspect committed output entry for partial files: " +
                error.message());
        }
    }
    if (error) {
        throw std::runtime_error(
            "cannot audit committed output tree for partial files: " +
            error.message());
    }
}

std::string resource_snapshots_json(
    const std::vector<resource_snapshot> & snapshots,
    std::size_t starting_token_position) {
    std::ostringstream output;
    output << '[';
    for (std::size_t i = 0; i < snapshots.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        output
            << "{\"token_position\":" << (starting_token_position + i)
            << ",\"after_decode\":"
            << resource_snapshot_json(snapshots[i]) << '}';
    }
    output << ']';
    return output.str();
}

void ensure_new_or_empty_directory(const fs::path & directory) {
    std::error_code error;
    if (fs::exists(directory, error)) {
        if (error || !fs::is_directory(directory, error)) {
            throw std::runtime_error(
                "output path is not an accessible directory: " +
                directory.string());
        }
        if (!fs::is_empty(directory, error) || error) {
            throw std::runtime_error(
                "output directory must be new or empty (immutable shard policy): " +
                directory.string());
        }
    } else if (!fs::create_directories(directory, error) || error) {
        throw std::runtime_error(
            "cannot create output directory " + directory.string() + ": " +
            error.message());
    }
}

void write_manifest_atomic(
    const fs::path & output_directory,
    const std::string & json) {
    const fs::path partial = output_directory / "manifest.json.partial";
    const fs::path final = output_directory / "manifest.json";
    {
        std::ofstream output(partial, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error(
                "cannot open manifest partial file: " + partial.string());
        }
        output << json;
        output.flush();
        if (!output) {
            throw std::runtime_error(
                "failed writing manifest partial file: " + partial.string());
        }
    }
    std::error_code error;
    fs::rename(partial, final, error);
    if (error) {
        throw std::runtime_error(
            "cannot atomically commit manifest: " + error.message());
    }
}

std::string model_description(const llama_model * model) {
    std::array<char, 1024> buffer{};
    const int32_t written =
        llama_model_desc(model, buffer.data(), buffer.size());
    if (written <= 0) {
        return "unknown";
    }
    return std::string(buffer.data());
}

bool decode_one(llama_context * context, llama_token token) {
    llama_batch batch = llama_batch_get_one(&token, 1);
    return llama_decode(context, batch) == 0;
}

int run_self_test() {
    const std::string input = "abc";
    const std::string expected =
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad";
    if (sha256_bytes(input.data(), input.size()) != expected) {
        std::cerr << "self-test failed: SHA-256 known-answer mismatch\n";
        return 1;
    }

    std::string association;
    const auto layer = infer_layer("ffn_moe_topk-39", association);
    if (!layer.has_value() || *layer != 39 ||
        association != "tensor_name_layer_suffix") {
        std::cerr << "self-test failed: layer inference mismatch\n";
        return 1;
    }
    if (json_escape("a\n\"b") != "a\\n\\\"b") {
        std::cerr << "self-test failed: JSON escaping mismatch\n";
        return 1;
    }
    source_snapshot rope_source;
    rope_source.name = "leaf_70";
    rope_source.operation = "NONE";
    rope_source.dtype = "i32";
    rope_source.shape = {4, 1, 1, 1};
    rope_source.strides = {4, 16, 16, 16};
    if (replay_singleton_source_identity_sha256(rope_source) !=
        "7aa719c0bb9e63d9f69100a6a90184fa55f4e048f21b677eafd40d31f69fab68") {
        std::cerr << "self-test failed: replay singleton source identity mismatch\n";
        return 1;
    }
    const std::vector<std::uint8_t> context_payload =
        encode_little_endian_i64(0x0102030405060708LL);
    const std::vector<std::uint8_t> expected_context_payload = {
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    };
    if (context_payload != expected_context_payload) {
        std::cerr << "self-test failed: little-endian i64 encoding mismatch\n";
        return 1;
    }
    const std::array<std::uint8_t, 4> position_payload = {0x39, 0x30, 0, 0};
    if (decode_little_endian_i32(position_payload.data()) != 12345 ||
        16U + 8U + 4096U + 1024U + 8U != 5152U) {
        std::cerr << "self-test failed: replay payload decoding/byte total mismatch\n";
        return 1;
    }
    // Controlled two-token test for the retained stream's global ordinal
    // domain. This is deliberately non-scientific and does not load a model.
    constexpr std::uint64_t self_test_graph_nodes = 184;
    constexpr std::array<std::uint64_t, 6> self_test_local_ordinals = {
        3, 31, 88, 121, 176, 183,
    };
    std::set<std::uint64_t> self_test_global_ordinals;
    for (std::uint64_t token_index = 0; token_index < 2; ++token_index) {
        for (const std::uint64_t local : self_test_local_ordinals) {
            const std::uint64_t global =
                token_index * self_test_graph_nodes + local;
            if (global / self_test_graph_nodes != token_index ||
                global % self_test_graph_nodes != local ||
                !self_test_global_ordinals.insert(global).second) {
                std::cerr
                    << "self-test failed: retained two-token ordinal collision\n";
                return 1;
            }
        }
    }
    if (self_test_global_ordinals.size() != 12) {
        std::cerr
            << "self-test failed: retained two-token ordinal multiplicity\n";
        return 1;
    }
    verify_avx2_fma_host(true);
    floating_point_contract fp_contract =
        configure_floating_point_contract(true);
    verify_floating_point_contract(fp_contract);
    if (!fp_contract.supported ||
        !fp_contract.verified ||
        !fp_contract.verified_at_completion ||
        (fp_contract.mxcsr_after &
         (MXCSR_DAZ | MXCSR_ROUNDING_CONTROL | MXCSR_FTZ)) != 0 ||
        fp_contract.fe_round_after != FE_TONEAREST) {
        std::cerr
            << "self-test failed: Q8 AVX2 floating-point contract mismatch\n";
        return 1;
    }
    std::cout
        << "llama-ranktrace-k2 self-test: PASS "
           "(including retained ordinals and replay-input wire contract)\n";
    return 0;
}

int run(const options & parsed_options) {
    options opts = parsed_options;
    if (opts.enforce_q8_avx2_contract &&
        std::string(RANKTRACE_LLAMA_COMMIT) !=
            "0e4a0362239713ea95a6864a17a8de4b0ad90d62") {
        throw std::runtime_error(
            "Q8 AVX2 contract requires the pinned llama.cpp commit");
    }
    if (opts.enforce_q8_avx2_contract &&
        RANKTRACE_Q8_REPACK_DISABLED != 1) {
        throw std::runtime_error(
            "Q8 AVX2 contract requires a build with GGML_CPU_REPACK=OFF");
    }
    verify_avx2_fma_host(opts.enforce_q8_avx2_contract);
    floating_point_contract fp_contract =
        configure_floating_point_contract(opts.enforce_q8_avx2_contract);
    const resource_snapshot resource_start = query_resource_snapshot();
    if (!opts.prompt_file.empty()) {
        opts.prompt = read_file(opts.prompt_file);
    }
    if (!opts.teacher_file.empty()) {
        opts.teacher_text = read_file(opts.teacher_file);
    }

    const fs::path model_path(opts.model_path);
    if (!fs::is_regular_file(model_path)) {
        throw std::runtime_error(
            "model path is not a regular file: " + model_path.string());
    }

    std::string observed_model_sha256;
    bool model_sha256_verified = false;
    if (opts.skip_model_hash) {
        std::cerr
            << "WARNING: --skip-model-hash marks this output diagnostic-only; "
               "it is not scientific evidence.\n";
    } else {
        std::cerr << "Verifying authoritative model SHA-256 read-only...\n";
        observed_model_sha256 = sha256_file(model_path);
        if (observed_model_sha256 != opts.expected_model_sha256) {
            throw std::runtime_error(
                "model SHA-256 mismatch: expected " +
                opts.expected_model_sha256 + ", observed " +
                observed_model_sha256);
        }
        model_sha256_verified = true;
    }

    backend_lifetime backend;
    const std::string llama_system_info = llama_print_system_info();
    if (opts.enforce_q8_avx2_contract &&
        (llama_system_info.find("AVX2 = 1") == std::string::npos ||
         llama_system_info.find("FMA = 1") == std::string::npos)) {
        throw std::runtime_error(
            "Q8 AVX2 contract requested but AVX2/FMA are unavailable");
    }
    if (!llama_supports_mmap()) {
        throw std::runtime_error(
            "this llama.cpp build does not support mmap; refusing model load");
    }

    ggml_backend_dev_t cpu_device =
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_device == nullptr) {
        throw std::runtime_error("CPU backend is unavailable");
    }
    ggml_backend_dev_t cpu_only_devices[] = {cpu_device, nullptr};

    llama_model_params model_params = llama_model_default_params();
    model_params.devices = cpu_only_devices;
    model_params.n_gpu_layers = 0;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.main_gpu = 0;

    std::cerr
        << "Loading model with CPU-only device list, mmap=true, mlock=false...\n";
    model_ptr model(
        llama_model_load_from_file(opts.model_path.c_str(), model_params),
        &llama_model_free);
    if (!model) {
        throw std::runtime_error("llama_model_load_from_file failed");
    }

    const llama_vocab * vocabulary = llama_model_get_vocab(model.get());
    std::vector<llama_token> prompt_tokens =
        tokenize(vocabulary, opts.prompt, true);
    std::vector<llama_token> all_teacher_tokens = opts.teacher_token_ids;
    if (all_teacher_tokens.empty()) {
        all_teacher_tokens = tokenize(vocabulary, opts.teacher_text, false);
    }
    if (opts.capture_token_offset > all_teacher_tokens.size()) {
        throw std::runtime_error(
            "--capture-token-offset exceeds the number of teacher tokens (" +
            std::to_string(opts.capture_token_offset) + " > " +
            std::to_string(all_teacher_tokens.size()) + ")");
    }
    std::vector<llama_token> replay_tokens(
        all_teacher_tokens.begin(),
        all_teacher_tokens.begin() +
            static_cast<std::ptrdiff_t>(opts.capture_token_offset));
    std::vector<llama_token> committed_tokens(
        all_teacher_tokens.begin() +
            static_cast<std::ptrdiff_t>(opts.capture_token_offset),
        all_teacher_tokens.end());
    if (opts.max_committed_tokens >= 0 &&
        committed_tokens.size() >
            static_cast<std::size_t>(opts.max_committed_tokens)) {
        committed_tokens.resize(
            static_cast<std::size_t>(opts.max_committed_tokens));
    }
    if (committed_tokens.empty()) {
        throw std::runtime_error(
            "teacher-forced input tokenized to zero committed tokens");
    }

    const std::uint64_t total_tokens =
        static_cast<std::uint64_t>(prompt_tokens.size()) +
        static_cast<std::uint64_t>(replay_tokens.size()) +
        static_cast<std::uint64_t>(committed_tokens.size());
    if (total_tokens + 8U > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("sequence exceeds llama context size range");
    }
    const std::uint32_t actual_context_size =
        std::max<std::uint32_t>(
            opts.context_size,
            static_cast<std::uint32_t>(total_tokens + 8U));

    std::unique_ptr<bounded_writer> writer;
    if (opts.mode == run_mode::enumerate) {
        writer = std::make_unique<bounded_writer>(
            opts.output_directory,
            writer_mode::enumerate,
            opts.queue_items,
            opts.queue_bytes);
    } else if (opts.mode == run_mode::capture) {
        writer = std::make_unique<bounded_writer>(
            opts.output_directory,
            writer_mode::capture,
            opts.queue_items,
            opts.queue_bytes);
    } else {
        ensure_new_or_empty_directory(opts.output_directory);
    }
    std::unique_ptr<bounded_writer> replay_input_writer;
    if (opts.mode == run_mode::capture) {
        replay_input_writer = std::make_unique<bounded_writer>(
            opts.output_directory,
            writer_mode::replay_inputs,
            opts.queue_items,
            opts.queue_bytes);
    }
    std::unique_ptr<bounded_writer> retained_writer;
    if (opts.mode == run_mode::capture ||
        opts.mode == run_mode::callback_disabled) {
        retained_writer = std::make_unique<bounded_writer>(
            opts.output_directory / "retained_reference",
            writer_mode::capture,
            opts.queue_items,
            opts.queue_bytes);
    }
    const auto abort_writers = [&]() {
        if (writer) {
            writer->abort();
        }
        if (replay_input_writer) {
            replay_input_writer->abort();
        }
        if (retained_writer) {
            retained_writer->abort();
        }
    };

    const fs::path logits_binary_partial =
        opts.output_directory / "final_logits.f32.partial";
    const fs::path logits_binary_final =
        opts.output_directory / "final_logits.f32";
    const fs::path logits_json_partial =
        opts.output_directory / "final_logits.jsonl.partial";
    const fs::path logits_json_final =
        opts.output_directory / "final_logits.jsonl";
    std::ofstream logits_binary_stream;
    std::ofstream logits_json_stream;
    std::uint64_t logits_payload_offset = 0;
    if (opts.write_final_logits) {
        logits_binary_stream.open(
            logits_binary_partial, std::ios::binary | std::ios::trunc);
        logits_json_stream.open(
            logits_json_partial, std::ios::binary | std::ios::trunc);
        if (!logits_binary_stream || !logits_json_stream) {
            abort_writers();
            throw std::runtime_error(
                "cannot open optional final-logits partial files");
        }
    }

    callback_state callback;
    callback.mode = opts.mode;
    callback.writer = writer.get();
    callback.retained_writer = retained_writer.get();
    callback.replay_input_writer = replay_input_writer.get();
    callback.replay_input_contract = opts.replay_input_contract;
    callback.max_tensor_bytes = opts.max_tensor_bytes;
    callback.graph_node_count = opts.graph_node_count;
    callback.graph_sha256 = opts.capture_graph_sha256;
    callback.capture_map_sha256 = opts.capture_map_sha256;
    for (const std::string & role :
         opts.replay_input_contract.required_semantic_roles) {
        callback.replay_input_counts.emplace(role, 0);
    }
    for (const capture_spec & spec : opts.captures) {
        callback.capture_entries.emplace(
            spec.local_graph_ordinal,
            capture_entry{spec, 0});
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = actual_context_size;
    context_params.n_batch = 1;
    context_params.n_ubatch = 1;
    context_params.n_seq_max = 1;
    context_params.n_outputs_max = 1;
    context_params.n_threads = opts.threads;
    context_params.n_threads_batch = opts.threads;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.no_perf = false;
    if (opts.mode != run_mode::callback_disabled) {
        context_params.cb_eval = evaluation_callback;
        context_params.cb_eval_user_data = &callback;
    } else {
        context_params.cb_eval = nullptr;
        context_params.cb_eval_user_data = nullptr;
    }
    if (opts.mode == run_mode::capture ||
        opts.mode == run_mode::callback_disabled) {
        context_params.cb_retained_output = retained_output_callback;
        context_params.cb_retained_output_user_data = &callback;
    } else {
        context_params.cb_retained_output = nullptr;
        context_params.cb_retained_output_user_data = nullptr;
    }

    context_ptr context(
        llama_init_from_model(model.get(), context_params),
        &llama_free);
    if (!context) {
        abort_writers();
        throw std::runtime_error(
            callback.fatal_error.empty()
                ? "llama_init_from_model failed"
                : "llama_init_from_model retained-output failure: " +
                    callback.fatal_error);
    }

    std::cerr
        << "Teacher-forced execution: prefix_tokens=" << prompt_tokens.size()
        << ", replay_tokens=" << replay_tokens.size()
        << ", committed_tokens=" << committed_tokens.size()
        << ", batch=1, ubatch=1, warmup=false\n";

    callback.active = false;
    for (llama_token token : prompt_tokens) {
        if (!decode_one(context.get(), token)) {
            abort_writers();
            throw std::runtime_error("llama_decode failed during prompt prefix");
        }
        if (!callback.fatal_error.empty()) {
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }
    }
    for (llama_token token : replay_tokens) {
        if (!decode_one(context.get(), token)) {
            abort_writers();
            throw std::runtime_error(
                "llama_decode failed during resume replay");
        }
        if (!callback.fatal_error.empty()) {
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }
    }

    const int32_t vocabulary_size = llama_vocab_n_tokens(vocabulary);
    std::vector<std::string> logits_sha256;
    std::vector<double> committed_token_seconds;
    std::vector<llama_token> captured_tokens;
    std::vector<resource_snapshot> per_token_resources;
    bool stopped_for_low_memory = false;
    std::size_t resume_capture_token_offset = opts.capture_token_offset;
    std::uint64_t minimum_available_physical_bytes =
        resource_start.system_available_physical_bytes;
    const auto run_start = std::chrono::steady_clock::now();

    for (std::size_t index = 0; index < committed_tokens.size(); ++index) {
        const resource_snapshot before_token = query_resource_snapshot();
        minimum_available_physical_bytes = std::min(
            minimum_available_physical_bytes,
            before_token.system_available_physical_bytes);
        if (opts.min_system_available_bytes != 0 &&
            before_token.system_available_physical_bytes <
                opts.min_system_available_bytes) {
            stopped_for_low_memory = true;
            resume_capture_token_offset =
                opts.capture_token_offset + index;
            std::cerr
                << "Stopping cleanly before committed token " << index
                << ": system available physical memory "
                << before_token.system_available_physical_bytes
                << " is below --min-system-available-bytes "
                << opts.min_system_available_bytes << ".\n"
                << "Resume with --capture-token-offset "
                << resume_capture_token_offset
                << " and a new --output directory.\n";
            break;
        }

        const llama_token token = committed_tokens[index];
        callback.current_context.sample_id = opts.sample_id;
        callback.current_context.sequence_id = opts.sequence_id;
        callback.current_context.prompt_domain = opts.prompt_domain;
        callback.current_context.token_position =
            static_cast<std::int64_t>(opts.capture_token_offset + index);
        callback.current_context.absolute_position =
            static_cast<std::int64_t>(
                prompt_tokens.size() + replay_tokens.size() + index);
        callback.current_context.context_length =
            static_cast<std::int64_t>(
                prompt_tokens.size() + replay_tokens.size() + index + 1);
        callback.current_context.token_id = token;
        if (!begin_replay_input_token(callback)) {
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }
        callback.active = opts.mode != run_mode::callback_disabled;
        callback.retained_active =
            opts.mode == run_mode::capture ||
            opts.mode == run_mode::callback_disabled;
        // The cb_eval ordinal stream starts at zero for the first committed
        // token because callbacks are inactive during prompt/replay. Keep the
        // independent retained-output stream in that same shard-local domain.
        callback.retained_token_index = index;

        const auto token_start = std::chrono::steady_clock::now();
        if (!decode_one(context.get(), token)) {
            callback.active = false;
            callback.retained_active = false;
            abort_writers();
            throw std::runtime_error(
                "llama_decode failed at committed token " +
                std::to_string(index));
        }
        if (!callback.fatal_error.empty()) {
            callback.active = false;
            callback.retained_active = false;
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }
        if (!finalize_replay_input_token(callback)) {
            callback.active = false;
            callback.retained_active = false;
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }
        callback.active = false;
        callback.retained_active = false;

        if (!callback.fatal_error.empty()) {
            abort_writers();
            throw std::runtime_error(callback.fatal_error);
        }

        const float * logits = llama_get_logits_ith(context.get(), -1);
        if (logits == nullptr) {
            abort_writers();
            throw std::runtime_error(
                "llama_get_logits_ith returned null at committed token " +
                std::to_string(index));
        }
        const std::size_t logits_byte_count =
            static_cast<std::size_t>(vocabulary_size) * sizeof(float);
        const std::string logits_hash =
            sha256_bytes(logits, logits_byte_count);
        logits_sha256.push_back(logits_hash);
        if (opts.write_final_logits) {
            logits_binary_stream.write(
                reinterpret_cast<const char *>(logits),
                static_cast<std::streamsize>(logits_byte_count));
            logits_json_stream
                << "{\"sample_id\":\"" << json_escape(opts.sample_id) << '"'
                << ",\"sequence_id\":\"" << json_escape(opts.sequence_id) << '"'
                << ",\"token_position\":"
                << (opts.capture_token_offset + index)
                << ",\"absolute_position\":"
                << (prompt_tokens.size() + replay_tokens.size() + index)
                << ",\"token_id\":" << token
                << ",\"dtype\":\"F32\""
                << ",\"shape\":[" << vocabulary_size << ']'
                << ",\"byte_strides\":[4]"
                << ",\"payload_file\":\"final_logits.f32\""
                << ",\"payload_offset\":" << logits_payload_offset
                << ",\"payload_length\":" << logits_byte_count
                << ",\"payload_sha256\":\"" << logits_hash << "\"}\n";
            if (!logits_binary_stream || !logits_json_stream) {
                abort_writers();
                throw std::runtime_error(
                    "failed writing optional final-logits calibration output");
            }
            logits_payload_offset += logits_byte_count;
        }
        captured_tokens.push_back(token);
        const auto token_elapsed =
            std::chrono::steady_clock::now() - token_start;
        committed_token_seconds.push_back(
            std::chrono::duration<double>(token_elapsed).count());
        const resource_snapshot after_token = query_resource_snapshot();
        minimum_available_physical_bytes = std::min(
            minimum_available_physical_bytes,
            after_token.system_available_physical_bytes);
        per_token_resources.push_back(after_token);
    }
    if (!stopped_for_low_memory) {
        resume_capture_token_offset =
            opts.capture_token_offset + captured_tokens.size();
    }

    const auto run_elapsed = std::chrono::steady_clock::now() - run_start;
    const double elapsed_seconds =
        std::chrono::duration<double>(run_elapsed).count();

    if (opts.mode == run_mode::capture) {
        std::vector<std::string> multiplicity_failures;
        for (const auto & pair : callback.capture_entries) {
            const std::uint64_t expected =
                static_cast<std::uint64_t>(captured_tokens.size()) *
                pair.second.spec.expected_per_token;
            if (pair.second.matched_count != expected) {
                multiplicity_failures.push_back(
                    "ordinal=" + std::to_string(pair.first) +
                    " name='" + pair.second.spec.tensor_name +
                    "' expected=" + std::to_string(expected) +
                    " observed=" +
                    std::to_string(pair.second.matched_count));
            }
        }
        if (!multiplicity_failures.empty() &&
            !(stopped_for_low_memory && captured_tokens.empty())) {
            abort_writers();
            std::ostringstream message;
            message << "ordinal-qualified capture multiplicity failure:";
            for (const std::string & failure : multiplicity_failures) {
                message << " [" << failure << ']';
            }
            throw std::runtime_error(message.str());
        }

        const std::uint64_t token_count =
            static_cast<std::uint64_t>(captured_tokens.size());
        std::vector<std::string> replay_failures;
        for (const std::string & role :
             callback.replay_input_contract.required_semantic_roles) {
            const std::uint64_t observed = callback.replay_input_counts.at(role);
            if (observed != token_count) {
                replay_failures.push_back(
                    "role='" + role + "' expected=" +
                    std::to_string(token_count) + " observed=" +
                    std::to_string(observed));
            }
        }
        if (callback.rope_source_read_count != 2U * token_count) {
            replay_failures.push_back(
                "rope_source_reads expected=" +
                std::to_string(2U * token_count) + " observed=" +
                std::to_string(callback.rope_source_read_count));
        }
        if (callback.rope_equality_check_count != token_count) {
            replay_failures.push_back(
                "rope_equality_checks expected=" +
                std::to_string(token_count) + " observed=" +
                std::to_string(callback.rope_equality_check_count));
        }
        if (callback.context_cross_check_count != token_count) {
            replay_failures.push_back(
                "context_cross_checks expected=" +
                std::to_string(token_count) + " observed=" +
                std::to_string(callback.context_cross_check_count));
        }
        if (callback.replay_token_active ||
            !callback.pending_rope_payload.empty() ||
            !callback.verified_rope_payload.empty()) {
            replay_failures.push_back(
                "replay callback state remains active or owns an incomplete ROPE read");
        }
        if (!replay_failures.empty()) {
            abort_writers();
            std::ostringstream message;
            message << "replay-input multiplicity/cross-check failure:";
            for (const std::string & failure : replay_failures) {
                message << " [" << failure << ']';
            }
            throw std::runtime_error(message.str());
        }
    }

    if (opts.mode == run_mode::capture ||
        opts.mode == run_mode::callback_disabled) {
        std::vector<std::string> retained_multiplicity_failures;
        for (const auto & pair : callback.capture_entries) {
            const bool retained = is_retained_equivalence_role(
                pair.second.spec.semantic_role);
            const std::uint64_t expected = retained
                ? static_cast<std::uint64_t>(captured_tokens.size())
                : 0;
            if (pair.second.retained_postgraph_count != expected ||
                pair.second.retained_copy_count != expected) {
                retained_multiplicity_failures.push_back(
                    "ordinal=" + std::to_string(pair.first) +
                    " role='" + pair.second.spec.semantic_role +
                    "' expected=" + std::to_string(expected) +
                    " postgraph=" +
                    std::to_string(pair.second.retained_postgraph_count) +
                    " copied=" +
                    std::to_string(pair.second.retained_copy_count));
            }
        }
        if (!retained_multiplicity_failures.empty()) {
            abort_writers();
            std::ostringstream message;
            message << "retained-output six-role multiplicity failure:";
            for (const std::string & failure :
                 retained_multiplicity_failures) {
                message << " [" << failure << ']';
            }
            throw std::runtime_error(message.str());
        }
    }

    writer_stats stats;
    if (writer) {
        std::string writer_error;
        if (!writer->finish(writer_error)) {
            abort_writers();
            throw std::runtime_error(
                "writer could not commit immutable output: " + writer_error);
        }
        stats = writer->stats();
    }
    writer_stats replay_input_stats;
    if (replay_input_writer) {
        std::string writer_error;
        if (!replay_input_writer->finish(writer_error)) {
            abort_writers();
            throw std::runtime_error(
                "replay-input writer could not commit immutable output: " +
                writer_error);
        }
        replay_input_stats = replay_input_writer->stats();
        const std::uint64_t token_count =
            static_cast<std::uint64_t>(captured_tokens.size());
        const std::uint64_t expected_records = token_count *
            callback.replay_input_contract.records_per_token;
        const std::uint64_t expected_payload_bytes = token_count *
            callback.replay_input_contract.payload_bytes_per_token;
        if (replay_input_stats.records_written != expected_records ||
            replay_input_stats.payload_bytes_written != expected_payload_bytes ||
            replay_input_stats.dropped_record_count != 0) {
            abort_writers();
            throw std::runtime_error(
                "committed replay-input writer totals differ: expected records=" +
                std::to_string(expected_records) + " bytes=" +
                std::to_string(expected_payload_bytes) + " observed records=" +
                std::to_string(replay_input_stats.records_written) + " bytes=" +
                std::to_string(replay_input_stats.payload_bytes_written) +
                " dropped=" +
                std::to_string(replay_input_stats.dropped_record_count));
        }
    }
    writer_stats retained_stats;
    if (retained_writer) {
        std::string writer_error;
        if (!retained_writer->finish(writer_error)) {
            abort_writers();
            throw std::runtime_error(
                "retained-output writer could not commit immutable output: " +
                writer_error);
        }
        retained_stats = retained_writer->stats();
    }

    if (opts.write_final_logits) {
        logits_binary_stream.flush();
        logits_json_stream.flush();
        if (!logits_binary_stream || !logits_json_stream) {
            throw std::runtime_error(
                "failed flushing optional final-logits calibration output");
        }
        logits_binary_stream.close();
        logits_json_stream.close();

        std::error_code rename_error;
        fs::rename(
            logits_binary_partial, logits_binary_final, rename_error);
        if (rename_error) {
            throw std::runtime_error(
                "cannot commit final_logits.f32: " +
                rename_error.message());
        }
        fs::rename(logits_json_partial, logits_json_final, rename_error);
        if (rename_error) {
            throw std::runtime_error(
                "cannot commit final_logits.jsonl: " +
                rename_error.message());
        }
    }

    require_no_partial_files(opts.output_directory);

    verify_floating_point_contract(fp_contract);
    const std::string raw_files_json =
        raw_file_provenance_json(
            opts.output_directory, opts.mode, opts.write_final_logits);
    std::ostringstream replay_input_capture_json;
    if (opts.mode == run_mode::capture) {
        const fs::path jsonl_path =
            opts.output_directory / "replay_inputs.jsonl";
        const fs::path payload_path =
            opts.output_directory / "replay_inputs.bin";
        std::error_code replay_size_error;
        const std::uintmax_t jsonl_byte_count =
            fs::file_size(jsonl_path, replay_size_error);
        if (replay_size_error) {
            throw std::runtime_error(
                "cannot measure replay_inputs.jsonl: " +
                replay_size_error.message());
        }
        const std::uintmax_t payload_byte_count =
            fs::file_size(payload_path, replay_size_error);
        if (replay_size_error) {
            throw std::runtime_error(
                "cannot measure replay_inputs.bin: " +
                replay_size_error.message());
        }
        if (payload_byte_count != replay_input_stats.payload_bytes_written) {
            throw std::runtime_error(
                "replay_inputs.bin file size differs from writer accounting");
        }
        replay_input_capture_json
            << '{'
            << "\"schema\":\"rankbounds-k2-replay-input-capture-v1\""
            << ",\"records_per_token\":"
            << opts.replay_input_contract.records_per_token
            << ",\"record_count\":"
            << replay_input_stats.records_written
            << ",\"payload_bytes_per_token\":"
            << opts.replay_input_contract.payload_bytes_per_token
            << ",\"total_payload_bytes\":"
            << replay_input_stats.payload_bytes_written
            << ",\"semantic_roles\":[";
        for (std::size_t index = 0;
             index < opts.replay_input_contract.required_semantic_roles.size();
             ++index) {
            if (index != 0) {
                replay_input_capture_json << ',';
            }
            replay_input_capture_json
                << '"'
                << json_escape(
                    opts.replay_input_contract.required_semantic_roles[index])
                << '"';
        }
        replay_input_capture_json
            << ']'
            << ",\"jsonl_file\":\"replay_inputs.jsonl\""
            << ",\"jsonl_sha256\":\"" << sha256_file(jsonl_path) << '"'
            << ",\"jsonl_byte_count\":" << jsonl_byte_count
            << ",\"payload_file\":\"replay_inputs.bin\""
            << ",\"payload_sha256\":\"" << sha256_file(payload_path) << '"'
            << ",\"payload_byte_count\":" << payload_byte_count
            << ",\"context_encoding\":\""
            << json_escape(opts.replay_input_contract.context_encoding) << '"'
            << ",\"context_definition\":\""
            << json_escape(opts.replay_input_contract.context_definition) << '"'
            << ",\"attention_kv_extent\":"
            << opts.replay_input_contract.context_attention_kv_extent
            << ",\"attention_kv_extent_definition\":\""
            << json_escape(
                opts.replay_input_contract.context_attention_kv_extent_definition)
            << '"'
            << ",\"rope_verifier_equality\":true"
            << '}';
    } else {
        replay_input_capture_json << "null";
    }
    const resource_snapshot resource_end = query_resource_snapshot();
    minimum_available_physical_bytes = std::min(
        minimum_available_physical_bytes,
        resource_end.system_available_physical_bytes);
    const std::string resume_hint =
        "llama-ranktrace-k2 <same model/input/capture arguments> "
        "--capture-token-offset " +
        std::to_string(resume_capture_token_offset) +
        " --output <NEW_EMPTY_OUTPUT_DIRECTORY>";

    std::ostringstream captures_json;
    captures_json << '[';
    bool first_capture = true;
    for (const auto & pair : callback.capture_entries) {
        if (!first_capture) {
            captures_json << ',';
        }
        first_capture = false;
        captures_json
            << "{\"local_graph_ordinal\":" << pair.first
            << ",\"tensor_name\":\""
            << json_escape(pair.second.spec.tensor_name) << '"'
            << ",\"operation\":\""
            << json_escape(pair.second.spec.operation) << '"'
            << ",\"dtype\":\""
            << json_escape(pair.second.spec.dtype) << '"'
            << ",\"shape\":"
            << fixed_array_json(pair.second.spec.shape)
            << ",\"byte_strides\":"
            << fixed_array_json(pair.second.spec.strides)
            << ",\"sources_identity_sha256\":\""
            << pair.second.spec.sources_identity_sha256 << '"'
            << ",\"semantic_role\":\""
            << json_escape(pair.second.spec.semantic_role) << '"'
            << ",\"expected_per_token\":"
            << pair.second.spec.expected_per_token
            << ",\"expected_name_multiplicity\":"
            << pair.second.spec.expected_name_multiplicity
            << ",\"matched_count\":" << pair.second.matched_count
            << ",\"retained_postgraph_count\":"
            << pair.second.retained_postgraph_count
            << ",\"retained_copy_count\":"
            << pair.second.retained_copy_count << '}';
    }
    captures_json << ']';

    const std::string cpu_name = ggml_backend_dev_name(cpu_device);
    const std::string cpu_description =
        ggml_backend_dev_description(cpu_device);
    const std::string description = model_description(model.get());

    std::ostringstream manifest;
    manifest
        << "{\n"
        << "  \"format\":\"llama-ranktrace-raw-v1\",\n"
        << "  \"scientific_trace_format\":false,\n"
        << "  \"conversion_required\":\"rankbounds-qwen-trace-v2 assembler and semantic validator\",\n"
        << "  \"mode\":\"" << mode_name(opts.mode) << "\",\n"
        << "  \"run_status\":\""
        << (stopped_for_low_memory ? "stopped_low_system_memory" : "complete")
        << "\",\n"
        << "  \"used_for_timing\":false,\n"
        << "  \"evidence_grade\":\"backend_capture_intermediate\",\n"
        << "  \"llama_cpp_commit\":\"" << RANKTRACE_LLAMA_COMMIT << "\",\n"
        << "  \"llama_build_info\":\"pinned-" << RANKTRACE_LLAMA_COMMIT << "\",\n"
        << "  \"llama_system_info\":\""
        << json_escape(llama_system_info) << "\",\n"
        << "  \"callback_api\":\"llama_context_params.cb_eval / ggml_backend_sched_eval_callback plus pinned llama_context_params.cb_retained_output\",\n"
        << "  \"callback_enabled\":"
        << (opts.mode != run_mode::callback_disabled ? "true" : "false")
        << ",\n"
        << "  \"cb_eval_null\":"
        << (opts.mode == run_mode::callback_disabled ? "true" : "false")
        << ",\n"
        << "  \"independent_internal_reference\":"
        << (opts.mode == run_mode::capture ||
                    opts.mode == run_mode::callback_disabled
                ? "true"
                : "false")
        << ",\n"
        << "  \"internal_reference_mechanism\":";
    if (opts.mode == run_mode::capture ||
        opts.mode == run_mode::callback_disabled) {
        manifest << "\"retained_graph_output_v1\"";
    } else {
        manifest << "null";
    }
    manifest
        << ",\n  \"capture_selection\":{\"policy\":\"ordinal_name_op_dtype_shape_strides_sources\"," 
        << "\"name_only_selection\":false,\"capture_map_path\":\""
        << json_escape(opts.capture_map_path.string())
        << "\",\"capture_map_sha256\":";
    if (opts.capture_map_sha256.empty()) {
        manifest << "null";
    } else {
        manifest << '"' << opts.capture_map_sha256 << '"';
    }
    manifest
        << ",\"graph_sha256\":";
    if (opts.capture_graph_sha256.empty()) {
        manifest << "null";
    } else {
        manifest << '"' << opts.capture_graph_sha256 << '"';
    }
    manifest
        << ",\"graph_node_count\":" << opts.graph_node_count << "},\n"
        << "  \"replay_input_capture\":"
        << replay_input_capture_json.str() << ",\n"
        << "  \"model_path\":\"" << json_escape(opts.model_path) << "\",\n"
        << "  \"model_description\":\"" << json_escape(description) << "\",\n"
        << "  \"expected_model_sha256\":\""
        << opts.expected_model_sha256 << "\",\n"
        << "  \"observed_model_sha256\":";
    if (observed_model_sha256.empty()) {
        manifest << "null";
    } else {
        manifest << '"' << observed_model_sha256 << '"';
    }
    manifest
        << ",\n  \"model_sha256_verified_by_tool\":"
        << (model_sha256_verified ? "true" : "false") << ",\n"
        << "  \"model_open_policy\":{\"read_only\":true,\"mmap\":true,\"mlock\":false},\n"
        << "  \"backend\":{\"cpu_only\":true,\"cpu_name\":\""
        << json_escape(cpu_name) << "\",\"cpu_description\":\""
        << json_escape(cpu_description)
        << "\",\"gpu_backend\":null,\"n_gpu_layers\":0,"
           "\"offload_kqv\":false,\"op_offload\":false,"
           "\"flash_attention\":\"disabled\"},\n"
        << "  \"q8_avx2_arithmetic_contract\":{"
        << "\"contract_id\":\"" << PINNED_Q8_AVX2_CONTRACT << "\","
        << "\"requested\":"
        << (opts.enforce_q8_avx2_contract ? "true" : "false") << ','
        << "\"status\":\""
        << (opts.enforce_q8_avx2_contract
                ? "enforced_and_verified"
                : "not_requested")
        << "\",\"grade_c_projection_arithmetic_ready\":"
        << (opts.enforce_q8_avx2_contract &&
                    fp_contract.verified_at_completion
                ? "true"
                : "false")
        << ",\"single_thread_required\":true,"
        << "\"single_thread_execution\":"
        << (opts.threads == 1 ? "true" : "false") << ','
        << "\"source_commit\":\"" << RANKTRACE_LLAMA_COMMIT << "\","
        << "\"cpu_repack_disabled_at_build\":"
        << (RANKTRACE_Q8_REPACK_DISABLED == 1 ? "true" : "false") << ','
        << "\"expected_graph_operation\":\"MUL_MAT_ID\","
        << "\"weight_type\":\"Q8_0\","
        << "\"dynamic_activation_type\":\"Q8_0\","
        << "\"dot_kernel\":\"ggml_vec_dot_q8_0_q8_0 AVX2/FMA\","
        << "\"runtime_kernel_identifier_observed\":false,"
        << "\"dispatch_audit\":\"pinned type trait plus "
           "GGML_CPU_REPACK=OFF build precondition\","
        << "\"floating_point_environment\":{"
        << "\"supported\":" << (fp_contract.supported ? "true" : "false")
        << ",\"mxcsr_before\":\"" << hex_u32(fp_contract.mxcsr_before)
        << "\",\"mxcsr_after\":\"" << hex_u32(fp_contract.mxcsr_after)
        << "\",\"mxcsr_final\":\"" << hex_u32(fp_contract.mxcsr_final)
        << "\",\"fe_round_before\":" << fp_contract.fe_round_before
        << ",\"fe_round_after\":" << fp_contract.fe_round_after
        << ",\"fe_round_final\":" << fp_contract.fe_round_final
        << ",\"rounding_mode\":\"round_to_nearest_ties_to_even\","
        << "\"rounding_control_bits\":0,"
        << "\"flush_to_zero\":false,\"denormals_are_zero\":false,"
        << "\"verified_initially\":"
        << (fp_contract.verified ? "true" : "false")
        << ",\"verified_at_completion\":"
        << (fp_contract.verified_at_completion ? "true" : "false")
        << "}},\n"
        << "  \"execution\":{\"teacher_forced\":true,\"free_generation\":false,"
           "\"warmup\":false,\"n_batch\":1,\"n_ubatch\":1,"
        << "\"n_ctx\":" << actual_context_size
        << ",\"threads\":" << opts.threads << "},\n"
        << "  \"sample_id\":\"" << json_escape(opts.sample_id) << "\",\n"
        << "  \"sequence_id\":\"" << json_escape(opts.sequence_id) << "\",\n"
        << "  \"prompt_domain\":\"" << json_escape(opts.prompt_domain) << "\",\n"
        << "  \"prompt_token_ids\":" << token_ids_json(prompt_tokens) << ",\n"
        << "  \"resume_replay_token_ids\":" << token_ids_json(replay_tokens) << ",\n"
        << "  \"capture_token_offset\":" << opts.capture_token_offset << ",\n"
        << "  \"planned_committed_token_ids\":"
        << token_ids_json(committed_tokens) << ",\n"
        << "  \"committed_token_ids\":" << token_ids_json(captured_tokens) << ",\n"
        << "  \"committed_token_count\":" << captured_tokens.size() << ",\n"
        << "  \"stopped_for_low_system_memory\":"
        << (stopped_for_low_memory ? "true" : "false") << ",\n"
        << "  \"resume_capture_token_offset\":"
        << resume_capture_token_offset << ",\n"
        << "  \"resume_command_hint\":";
    if (stopped_for_low_memory) {
        manifest << '"' << json_escape(resume_hint) << '"';
    } else {
        manifest << "null";
    }
    manifest
        << ",\n  \"final_logits_written\":"
        << (opts.write_final_logits ? "true" : "false") << ",\n"
        << "  \"final_logits_raw_f32_sha256\":"
        << strings_json(logits_sha256) << ",\n"
        << "  \"committed_token_seconds\":"
        << doubles_json(committed_token_seconds) << ",\n"
        << "  \"elapsed_committed_seconds\":"
        << std::setprecision(17) << elapsed_seconds << ",\n"
        << "  \"capture_specs\":" << captures_json.str() << ",\n"
        << "  \"strict_ask_filter\":true,\n"
        << "  \"ordinal_qualified_capture\":true,\n"
        << "  \"enumeration_forces_tensor_copy\":false,\n"
        << "  \"capture_copy_owned_before_callback_return\":true,\n"
        << "  \"retained_output\":{"
        << "\"enabled\":"
        << (opts.mode == run_mode::capture ||
                    opts.mode == run_mode::callback_disabled
                ? "true"
                : "false")
        << ",\"retention_applied_in_both_equivalence_arms\":true"
        << ",\"semantic_roles\":["
           "\"layer38_recurrent_state_before\","
           "\"layer38_recurrent_state_after\","
           "\"layer38_routed_aggregate\","
           "\"layer39_routed_aggregate\","
           "\"final_hidden_state\","
           "\"final_logits\"]"
        << ",\"reserve_policy\":\"stable_name_op_dtype_capacity_selection\""
        << ",\"actual_select_and_copy_policy\":\"ordinal_name_op_dtype_shape_strides_sources\""
        << ",\"view_root_marking\":true"
        << ",\"post_graph_full_scheduler_sync\":true"
        << ",\"scheduler_segmentation\":false"
        << ",\"copy_owned_after_graph_completion\":true"
        << ",\"reserve_graph_count\":"
        << callback.retained_reserve_graph_count
        << ",\"select_graph_count\":"
        << callback.retained_select_graph_count
        << ",\"records_written\":"
        << retained_stats.records_written
        << ",\"payload_bytes_written\":"
        << retained_stats.payload_bytes_written
        << ",\"queue\":{\"max_items\":" << opts.queue_items
        << ",\"max_bytes\":" << opts.queue_bytes
        << ",\"max_tensor_bytes\":" << opts.max_tensor_bytes
        << ",\"peak_items\":" << retained_stats.peak_queue_items
        << ",\"peak_bytes\":" << retained_stats.peak_queue_bytes
        << ",\"stall_count\":" << retained_stats.queue_stall_count
        << ",\"stall_nanoseconds\":"
        << retained_stats.queue_stall_nanoseconds
        << ",\"dropped_record_count\":"
        << retained_stats.dropped_record_count << "}},\n"
        << "  \"queue\":{\"max_items\":" << opts.queue_items
        << ",\"max_bytes\":" << opts.queue_bytes
        << ",\"max_tensor_bytes\":" << opts.max_tensor_bytes
        << ",\"peak_items\":" << stats.peak_queue_items
        << ",\"peak_bytes\":" << stats.peak_queue_bytes
        << ",\"stall_count\":" << stats.queue_stall_count
        << ",\"stall_nanoseconds\":" << stats.queue_stall_nanoseconds
        << ",\"dropped_record_count\":" << stats.dropped_record_count << "},\n"
        << "  \"records_written\":" << stats.records_written << ",\n"
        << "  \"payload_bytes_written\":" << stats.payload_bytes_written << ",\n"
        << "  \"partial_files_after_commit\":0,\n"
        << "  \"raw_files\":" << raw_files_json << ",\n"
        << "  \"resource_policy\":{\"min_system_available_bytes\":"
        << opts.min_system_available_bytes
        << ",\"checked_before_each_committed_token\":true},\n"
        << "  \"resource_start\":" << resource_snapshot_json(resource_start) << ",\n"
        << "  \"resource_end\":" << resource_snapshot_json(resource_end) << ",\n"
        << "  \"resource_deltas\":{"
        << "\"process_page_faults\":"
        << saturating_difference(
            resource_end.process_page_fault_count,
            resource_start.process_page_fault_count)
        << ",\"process_io_read_operations\":"
        << saturating_difference(
            resource_end.process_io_read_operations,
            resource_start.process_io_read_operations)
        << ",\"process_io_write_operations\":"
        << saturating_difference(
            resource_end.process_io_write_operations,
            resource_start.process_io_write_operations)
        << ",\"process_io_read_bytes\":"
        << saturating_difference(
            resource_end.process_io_read_bytes,
            resource_start.process_io_read_bytes)
        << ",\"process_io_write_bytes\":"
        << saturating_difference(
            resource_end.process_io_write_bytes,
            resource_start.process_io_write_bytes)
        << "},\n"
        << "  \"process_peak_working_set_bytes\":"
        << resource_end.process_peak_working_set_bytes << ",\n"
        << "  \"process_private_commit_bytes_end\":"
        << resource_end.process_private_commit_bytes << ",\n"
        << "  \"minimum_observed_system_available_physical_bytes\":"
        << minimum_available_physical_bytes << ",\n"
        << "  \"per_token_resource_snapshots\":"
        << resource_snapshots_json(
            per_token_resources, opts.capture_token_offset) << ",\n"
        << "  \"process_io_counter_semantics\":\""
        << json_escape(resource_counter_semantics()) << "\",\n"
        << "  \"raw_dtype_preserved\":true,\n"
        << "  \"backend_kernel_fusion_observable_from_callback\":false,\n"
        << "  \"notes\":["
           "\"Enumeration reports graph-composite/fused candidates but cb_eval does not expose backend kernel-fusion decisions.\","
           "\"Capture identities must be frozen by ordinal/name/op/dtype/shape/strides/sources after inspecting a fresh graph.jsonl.\","
           "\"This raw capture is not rankbounds-qwen-trace-v2 until assembled and validated downstream.\""
           "]\n"
        << "}\n";
    write_manifest_atomic(opts.output_directory, manifest.str());
    require_no_partial_files(opts.output_directory);

    std::cout
        << "llama-ranktrace-k2 completed: mode=" << mode_name(opts.mode)
        << ", committed_tokens=" << captured_tokens.size()
        << ", records=" << stats.records_written
        << ", retained_records=" << retained_stats.records_written
        << ", dropped=0, output=" << opts.output_directory.string() << "\n";
    return 0;
}

} // namespace
} // namespace ranktrace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    try {
        const ranktrace::options opts = ranktrace::parse_options(argc, argv);
        if (opts.show_help) {
            ranktrace::print_help(argv[0]);
            return 0;
        }
        if (opts.show_version) {
            std::cout
                << "llama-ranktrace-k2 1.0\n"
                << "llama.cpp " << RANKTRACE_LLAMA_COMMIT << "\n"
                << "build pinned-" << RANKTRACE_LLAMA_COMMIT << "\n";
            return 0;
        }
        if (opts.self_test) {
            return ranktrace::run_self_test();
        }
        return ranktrace::run(opts);
    } catch (const std::exception & exception) {
        std::cerr << "llama-ranktrace-k2: ERROR: " << exception.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "llama-ranktrace-k2: ERROR: unknown failure\n";
        return 1;
    }
}
