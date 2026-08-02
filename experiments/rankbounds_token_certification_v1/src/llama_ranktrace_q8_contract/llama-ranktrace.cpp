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

#if defined(_WIN32)
#include <immintrin.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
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
    std::string tensor_name;
    std::string semantic_role;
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
    int threads = std::max(1U, std::thread::hardware_concurrency());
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
    bool show_help = false;
    bool show_version = false;
    bool self_test = false;
    bool write_final_logits = false;
};

struct capture_entry {
    std::string semantic_role;
    std::uint64_t matched_count = 0;
};

struct callback_state {
    run_mode mode = run_mode::enumerate;
    bounded_writer * writer = nullptr;
    std::map<std::string, capture_entry> capture_entries;
    std::size_t max_tensor_bytes = 0;
    bool active = false;
    capture_context current_context;
    std::uint64_t next_ask_ordinal = 0;
    ggml_tensor * pending_tensor = nullptr;
    std::uint64_t pending_ordinal = 0;
    std::string pending_role;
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
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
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
            "--enforce-q8-avx2-contract requires Windows x86-64");
    }
#endif
    if (requested && !result.verified) {
        throw std::runtime_error(
            "unable to establish RN-even MXCSR with FTZ=0 and DAZ=0");
    }
    return result;
}

void verify_floating_point_contract(floating_point_contract & result) {
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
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
#else
    throw std::runtime_error(
        "resource telemetry is implemented only for the experiment's Windows target");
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
    static const std::set<std::string> roles = {
        "x_gu",
        "selected_experts",
        "routing_weights",
        "x_down",
        "gate_reference",
        "up_reference",
        "swiglu_reference",
        "down_reference",
        "aggregate_reference",
        "final_logits",
        "diagnostic",
        "raw",
    };
    return roles.count(role) != 0;
}

capture_spec parse_capture_spec(const std::string & argument) {
    const std::size_t separator = argument.rfind('=');
    if (separator == std::string::npos ||
        separator == 0 ||
        separator + 1 == argument.size()) {
        throw std::invalid_argument(
            "--capture must be EXACT_TENSOR_NAME=SEMANTIC_ROLE");
    }
    capture_spec result{
        argument.substr(0, separator),
        argument.substr(separator + 1),
    };
    if (!valid_semantic_role(result.semantic_role)) {
        throw std::invalid_argument(
            "unsupported --capture semantic role: " + result.semantic_role);
    }
    return result;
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
        << "llama-ranktrace: strict low-memory ggml graph enumerator/raw tensor capture\n\n"
        << "Pinned llama.cpp commit: " << RANKTRACE_LLAMA_COMMIT << "\n"
        << "Callback API: llama_context_params.cb_eval / "
           "ggml_backend_sched_eval_callback\n\n"
        << "Usage:\n"
        << "  " << executable << " --mode MODE --model MODEL.gguf --output DIR [options]\n\n"
        << "Modes:\n"
        << "  disabled   No cb_eval installed; writes deterministic final-logit checksums.\n"
        << "  enumerate  Installs cb_eval, logs graph metadata, and returns false for every\n"
        << "             ask=true call. No graph tensor is forced to materialize for logging.\n"
        << "  capture    Installs cb_eval and returns true only for exact --capture names.\n\n"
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
        << "  --capture NAME=ROLE          Exact tensor name and semantic role; repeatable.\n"
        << "                               No regex/glob/substring selection is supported.\n"
        << "  --capture-name NAME          Exact name with role=raw; repeatable.\n"
        << "  Roles: x_gu, selected_experts, routing_weights, x_down,\n"
        << "         gate_reference, up_reference, swiglu_reference, down_reference,\n"
        << "         aggregate_reference, final_logits, diagnostic, raw.\n\n"
        << "Isolation and memory controls:\n"
        << "  -o, --output DIR             New or empty output directory. Final files are\n"
        << "                               atomically renamed from .partial after success.\n"
        << "  --queue-items N              Bounded writer queue record count (default 128).\n"
        << "  --queue-bytes N              Bounded queued bytes (default 268435456).\n"
        << "  --max-tensor-bytes N         Refuse a selected tensor above N bytes\n"
        << "                               (default 67108864).\n"
        << "  --min-system-available-bytes N\n"
        << "                               Stop cleanly before the next committed token if\n"
        << "                               Windows available RAM is below N (default\n"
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
        } else if (argument == "--capture") {
            result.captures.push_back(
                parse_capture_spec(require_value(i, "--capture")));
        } else if (argument == "--capture-name") {
            const std::string name = require_value(i, "--capture-name");
            if (name.empty()) {
                throw std::invalid_argument("--capture-name cannot be empty");
            }
            result.captures.push_back({name, "raw"});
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
    if (result.mode == run_mode::capture && result.captures.empty()) {
        throw std::invalid_argument(
            "capture mode requires at least one exact --capture or --capture-name");
    }
    if (result.mode != run_mode::capture && !result.captures.empty()) {
        throw std::invalid_argument(
            "--capture/--capture-name is valid only with --mode capture");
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
    if (result.threads <= 0) {
        throw std::invalid_argument("--threads must be positive");
    }
    if (result.enforce_q8_avx2_contract && result.threads != 1) {
        throw std::invalid_argument(
            "--enforce-q8-avx2-contract requires --threads 1 because MXCSR "
            "is thread-local");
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

    std::set<std::string> names;
    for (const capture_spec & spec : result.captures) {
        if (!names.insert(spec.tensor_name).second) {
            throw std::invalid_argument(
                "duplicate exact capture tensor name: " + spec.tensor_name);
        }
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

            const auto found = state.capture_entries.find(tensor->name);
            if (found == state.capture_entries.end()) {
                // Strict exact-name filter: no regex, glob, prefix, or heuristic.
                return false;
            }
            state.pending_tensor = tensor;
            state.pending_ordinal = ordinal;
            state.pending_role = found->second.semantic_role;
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
        if (tensor->buffer == nullptr || tensor->data == nullptr) {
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
        ggml_backend_tensor_get(
            tensor, item.payload.data(), 0, item.payload.size());

        std::string error;
        if (!state.writer->enqueue(std::move(item), error)) {
            set_callback_error(
                state, "capture writer enqueue failed: " + error);
            return false;
        }
        ++state.capture_entries.at(tensor->name).matched_count;
        state.pending_tensor = nullptr;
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
        names = {"tensors.jsonl", "tensors.bin"};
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
    std::cout << "llama-ranktrace self-test: PASS\n";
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
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error(
                "cannot open optional final-logits partial files");
        }
    }

    callback_state callback;
    callback.mode = opts.mode;
    callback.writer = writer.get();
    callback.max_tensor_bytes = opts.max_tensor_bytes;
    for (const capture_spec & spec : opts.captures) {
        callback.capture_entries.emplace(
            spec.tensor_name,
            capture_entry{spec.semantic_role, 0});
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

    context_ptr context(
        llama_init_from_model(model.get(), context_params),
        &llama_free);
    if (!context) {
        if (writer) {
            writer->abort();
        }
        throw std::runtime_error("llama_init_from_model failed");
    }

    std::cerr
        << "Teacher-forced execution: prefix_tokens=" << prompt_tokens.size()
        << ", replay_tokens=" << replay_tokens.size()
        << ", committed_tokens=" << committed_tokens.size()
        << ", batch=1, ubatch=1, warmup=false\n";

    callback.active = false;
    for (llama_token token : prompt_tokens) {
        if (!decode_one(context.get(), token)) {
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error("llama_decode failed during prompt prefix");
        }
        if (!callback.fatal_error.empty()) {
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error(callback.fatal_error);
        }
    }
    for (llama_token token : replay_tokens) {
        if (!decode_one(context.get(), token)) {
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error(
                "llama_decode failed during resume replay");
        }
        if (!callback.fatal_error.empty()) {
            if (writer) {
                writer->abort();
            }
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
        callback.active = opts.mode != run_mode::callback_disabled;

        const auto token_start = std::chrono::steady_clock::now();
        if (!decode_one(context.get(), token)) {
            callback.active = false;
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error(
                "llama_decode failed at committed token " +
                std::to_string(index));
        }
        callback.active = false;

        if (!callback.fatal_error.empty()) {
            if (writer) {
                writer->abort();
            }
            throw std::runtime_error(callback.fatal_error);
        }

        const float * logits = llama_get_logits_ith(context.get(), -1);
        if (logits == nullptr) {
            if (writer) {
                writer->abort();
            }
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
                if (writer) {
                    writer->abort();
                }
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
        std::vector<std::string> missing;
        for (const auto & pair : callback.capture_entries) {
            if (pair.second.matched_count == 0) {
                missing.push_back(pair.first);
            }
        }
        if (!missing.empty() &&
            !(stopped_for_low_memory && captured_tokens.empty())) {
            writer->abort();
            std::ostringstream message;
            message << "exact capture names never materialized:";
            for (const std::string & name : missing) {
                message << " '" << name << "'";
            }
            throw std::runtime_error(message.str());
        }
    }

    writer_stats stats;
    if (writer) {
        std::string writer_error;
        if (!writer->finish(writer_error)) {
            throw std::runtime_error(
                "writer could not commit immutable output: " + writer_error);
        }
        stats = writer->stats();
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

    verify_floating_point_contract(fp_contract);
    const std::string raw_files_json =
        raw_file_provenance_json(
            opts.output_directory, opts.mode, opts.write_final_logits);
    const resource_snapshot resource_end = query_resource_snapshot();
    minimum_available_physical_bytes = std::min(
        minimum_available_physical_bytes,
        resource_end.system_available_physical_bytes);
    const std::string resume_hint =
        "llama-ranktrace.exe <same model/input/capture arguments> "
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
            << "{\"tensor_name\":\"" << json_escape(pair.first) << '"'
            << ",\"semantic_role\":\""
            << json_escape(pair.second.semantic_role) << '"'
            << ",\"matched_count\":" << pair.second.matched_count << '}';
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
        << "  \"callback_api\":\"llama_context_params.cb_eval / ggml_backend_sched_eval_callback\",\n"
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
        << "  \"enumeration_forces_tensor_copy\":false,\n"
        << "  \"capture_copy_owned_before_callback_return\":true,\n"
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
        << "  \"process_io_counter_semantics\":\"Windows GetProcessIoCounters; includes process file I/O and is not asserted to equal physical NVMe traffic\",\n"
        << "  \"raw_dtype_preserved\":true,\n"
        << "  \"backend_kernel_fusion_observable_from_callback\":false,\n"
        << "  \"notes\":["
           "\"Enumeration reports graph-composite/fused candidates but cb_eval does not expose backend kernel-fusion decisions.\","
           "\"Semantic tensor names must be selected only after inspecting graph.jsonl.\","
           "\"This raw capture is not rankbounds-qwen-trace-v2 until assembled and validated downstream.\""
           "]\n"
        << "}\n";
    write_manifest_atomic(opts.output_directory, manifest.str());

    std::cout
        << "llama-ranktrace completed: mode=" << mode_name(opts.mode)
        << ", committed_tokens=" << captured_tokens.size()
        << ", records=" << stats.records_written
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
                << "llama-ranktrace 1.0\n"
                << "llama.cpp " << RANKTRACE_LLAMA_COMMIT << "\n"
                << "build pinned-" << RANKTRACE_LLAMA_COMMIT << "\n";
            return 0;
        }
        if (opts.self_test) {
            return ranktrace::run_self_test();
        }
        return ranktrace::run(opts);
    } catch (const std::exception & exception) {
        std::cerr << "llama-ranktrace: ERROR: " << exception.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "llama-ranktrace: ERROR: unknown failure\n";
        return 1;
    }
}
