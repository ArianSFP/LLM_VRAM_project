#include "trace-writer.h"

#include "sha256.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace ranktrace {
namespace {

template<typename T, std::size_t N>
void append_array(std::ostream & output, const std::array<T, N> & values) {
    output << '[';
    for (std::size_t i = 0; i < N; ++i) {
        if (i != 0) {
            output << ',';
        }
        output << values[i];
    }
    output << ']';
}

void prepare_output_directory(
    const std::filesystem::path & directory,
    bool require_empty) {
    std::error_code error;
    if (std::filesystem::exists(directory, error)) {
        if (error) {
            throw std::runtime_error("cannot inspect output directory: " + error.message());
        }
        if (!std::filesystem::is_directory(directory, error) || error) {
            throw std::runtime_error("output path is not a directory: " + directory.string());
        }
        if (require_empty &&
            (!std::filesystem::is_empty(directory, error) || error)) {
            throw std::runtime_error(
                "output directory must be new or empty (immutable shard policy): " +
                directory.string());
        }
    } else {
        if (!std::filesystem::create_directories(directory, error) || error) {
            throw std::runtime_error(
                "cannot create output directory " + directory.string() + ": " +
                error.message());
        }
    }
}

} // namespace

std::string json_escape(const std::string & value) {
    std::ostringstream output;
    for (const unsigned char character : value) {
        switch (character) {
            case '"':  output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (character < 0x20) {
                    output
                        << "\\u"
                        << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned>(character)
                        << std::dec << std::setw(0);
                } else {
                    output << static_cast<char>(character);
                }
        }
    }
    return output.str();
}

std::string tensor_snapshot_json(const tensor_snapshot & tensor) {
    std::ostringstream output;
    output
        << "\"callback_ask_ordinal\":" << tensor.callback_ask_ordinal
        << ",\"name\":\"" << json_escape(tensor.name) << '"'
        << ",\"operation\":\"" << json_escape(tensor.operation) << '"'
        << ",\"operation_description\":\""
        << json_escape(tensor.operation_description) << '"'
        << ",\"dtype\":\"" << json_escape(tensor.dtype) << '"'
        << ",\"shape\":";
    append_array(output, tensor.shape);
    output << ",\"byte_strides\":";
    append_array(output, tensor.strides);
    output
        << ",\"byte_count\":" << tensor.byte_count
        << ",\"flags\":" << tensor.flags
        << ",\"layer\":";
    if (tensor.layer < 0) {
        output << "null";
    } else {
        output << tensor.layer;
    }
    output
        << ",\"layer_association\":\""
        << json_escape(tensor.layer_association) << '"'
        << ",\"contiguous\":" << (tensor.contiguous ? "true" : "false")
        << ",\"contiguous_rows\":" << (tensor.contiguous_rows ? "true" : "false")
        << ",\"is_view\":" << (tensor.is_view ? "true" : "false")
        << ",\"fusion\":{"
        << "\"graph_composite_or_fused_candidate\":"
        << (tensor.graph_composite_or_fused_candidate ? "true" : "false")
        << ",\"classification\":\""
        << json_escape(tensor.fusion_classification) << '"'
        << ",\"backend_kernel_fusion_observable\":false"
        << "}"
        << ",\"source_tensors\":[";

    for (std::size_t i = 0; i < tensor.sources.size(); ++i) {
        if (i != 0) {
            output << ',';
        }
        const source_snapshot & source = tensor.sources[i];
        output
            << "{\"name\":\"" << json_escape(source.name) << '"'
            << ",\"operation\":\"" << json_escape(source.operation) << '"'
            << ",\"dtype\":\"" << json_escape(source.dtype) << '"'
            << ",\"shape\":";
        append_array(output, source.shape);
        output << ",\"byte_strides\":";
        append_array(output, source.strides);
        output << '}';
    }
    output << ']';
    return output.str();
}

std::size_t write_item::budget_bytes() const {
    // The fixed allowance conservatively accounts for strings and deque
    // bookkeeping without expensive exact heap-capacity accounting.
    std::size_t strings =
        tensor.name.size() +
        tensor.operation.size() +
        tensor.operation_description.size() +
        tensor.dtype.size() +
        tensor.layer_association.size() +
        tensor.fusion_classification.size() +
        context.sample_id.size() +
        context.sequence_id.size() +
        context.prompt_domain.size() +
        semantic_role.size() +
        record_kind.size() +
        replay_source_identity_sha256.size() +
        replay_encoding.size() +
        replay_definition.size() +
        graph_sha256.size() +
        capture_map_sha256.size();
    for (const source_snapshot & source : tensor.sources) {
        strings += source.name.size() + source.operation.size() + source.dtype.size();
    }
    for (const replay_consumer_identity & consumer : replay_consumers) {
        strings += consumer.graph_identity_sha256.size();
    }
    return payload.size() + strings + 4096;
}

bounded_writer::bounded_writer(
    const std::filesystem::path & output_directory,
    writer_mode mode,
    std::size_t max_queue_items,
    std::size_t max_queue_bytes)
    : output_directory_(output_directory),
      mode_(mode),
      max_queue_items_(max_queue_items),
      max_queue_bytes_(max_queue_bytes) {
    if (max_queue_items_ == 0 || max_queue_bytes_ == 0) {
        throw std::invalid_argument("writer queue limits must be positive");
    }

    prepare_output_directory(
        output_directory_, mode_ != writer_mode::replay_inputs);

    if (mode_ == writer_mode::enumerate) {
        json_partial_path_ = output_directory_ / "graph.jsonl.partial";
        json_final_path_   = output_directory_ / "graph.jsonl";
    } else if (mode_ == writer_mode::capture) {
        json_partial_path_   = output_directory_ / "tensors.jsonl.partial";
        json_final_path_     = output_directory_ / "tensors.jsonl";
        binary_partial_path_ = output_directory_ / "tensors.bin.partial";
        binary_final_path_   = output_directory_ / "tensors.bin";
    } else {
        json_partial_path_   = output_directory_ / "replay_inputs.jsonl.partial";
        json_final_path_     = output_directory_ / "replay_inputs.jsonl";
        binary_partial_path_ = output_directory_ / "replay_inputs.bin.partial";
        binary_final_path_   = output_directory_ / "replay_inputs.bin";
    }
    for (const std::filesystem::path & path : {
             json_partial_path_, json_final_path_,
             binary_partial_path_, binary_final_path_}) {
        if (!path.empty() && std::filesystem::exists(path)) {
            throw std::runtime_error(
                "writer target already exists under immutable output policy: " +
                path.string());
        }
    }

    json_stream_.open(json_partial_path_, std::ios::binary | std::ios::trunc);
    if (!json_stream_) {
        throw std::runtime_error(
            "cannot open writer metadata file: " + json_partial_path_.string());
    }
    if (mode_ != writer_mode::enumerate) {
        binary_stream_.open(binary_partial_path_, std::ios::binary | std::ios::trunc);
        if (!binary_stream_) {
            throw std::runtime_error(
                "cannot open writer payload file: " + binary_partial_path_.string());
        }
    }

    thread_ = std::thread(&bounded_writer::run, this);
}

bounded_writer::~bounded_writer() {
    abort();
}

bool bounded_writer::enqueue(write_item item, std::string & error) {
    const std::size_t item_bytes = item.budget_bytes();
    if (item_bytes > max_queue_bytes_) {
        error =
            "single record exceeds --queue-bytes (" +
            std::to_string(item_bytes) + " > " +
            std::to_string(max_queue_bytes_) + ")";
        return false;
    }

    const auto stall_start = std::chrono::steady_clock::now();
    bool stalled = false;

    std::unique_lock<std::mutex> lock(mutex_);
    if (queue_.size() >= max_queue_items_ ||
        queued_bytes_ + item_bytes > max_queue_bytes_) {
        stalled = true;
        ++stats_.queue_stall_count;
    }

    not_full_.wait(lock, [&] {
        return aborted_ || !failure_.empty() ||
            (!closing_ &&
             queue_.size() < max_queue_items_ &&
             queued_bytes_ + item_bytes <= max_queue_bytes_);
    });

    if (stalled) {
        const auto elapsed = std::chrono::steady_clock::now() - stall_start;
        stats_.queue_stall_nanoseconds +=
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    }

    if (aborted_ || closing_ || !failure_.empty()) {
        error = !failure_.empty() ? failure_ : "writer is closing";
        return false;
    }

    queued_bytes_ += item_bytes;
    queue_.push_back(std::move(item));
    stats_.peak_queue_items = std::max(stats_.peak_queue_items, queue_.size());
    stats_.peak_queue_bytes = std::max(stats_.peak_queue_bytes, queued_bytes_);
    lock.unlock();
    not_empty_.notify_one();
    return true;
}

void bounded_writer::write_one(const write_item & item) {
    if (mode_ == writer_mode::enumerate) {
        json_stream_ << '{' << tensor_snapshot_json(item.tensor) << "}\n";
    } else if (mode_ == writer_mode::capture) {
        const std::uint64_t offset = stats_.payload_bytes_written;
        if (!item.payload.empty()) {
            binary_stream_.write(
                reinterpret_cast<const char *>(item.payload.data()),
                static_cast<std::streamsize>(item.payload.size()));
        }
        if (!binary_stream_) {
            throw std::runtime_error("failed writing capture payload");
        }

        const std::string payload_hash =
            sha256_bytes(item.payload.data(), item.payload.size());
        json_stream_
            << "{\"sample_id\":\"" << json_escape(item.context.sample_id) << '"'
            << ",\"sequence_id\":\"" << json_escape(item.context.sequence_id) << '"'
            << ",\"prompt_domain\":\"" << json_escape(item.context.prompt_domain) << '"'
            << ",\"token_position\":" << item.context.token_position
            << ",\"absolute_position\":" << item.context.absolute_position
            << ",\"context_length\":" << item.context.context_length
            << ",\"token_id\":" << item.context.token_id
            << ",\"semantic_role\":\"" << json_escape(item.semantic_role) << '"'
            << ',' << tensor_snapshot_json(item.tensor)
            << ",\"payload_file\":\"tensors.bin\""
            << ",\"payload_offset\":" << offset
            << ",\"payload_length\":" << item.payload.size()
            << ",\"payload_sha256\":\"" << payload_hash << "\"}\n";

        stats_.payload_bytes_written += item.payload.size();
    } else {
        const std::uint64_t offset = stats_.payload_bytes_written;
        if (!item.payload.empty()) {
            binary_stream_.write(
                reinterpret_cast<const char *>(item.payload.data()),
                static_cast<std::streamsize>(item.payload.size()));
        }
        if (!binary_stream_) {
            throw std::runtime_error("failed writing replay-input payload");
        }
        const std::string payload_hash =
            sha256_bytes(item.payload.data(), item.payload.size());
        json_stream_
            << "{\"schema\":\"rankbounds-k2-replay-input-record-v1\""
            << ",\"sample_id\":\"" << json_escape(item.context.sample_id) << '"'
            << ",\"sequence_id\":\"" << json_escape(item.context.sequence_id) << '"'
            << ",\"prompt_domain\":\"" << json_escape(item.context.prompt_domain) << '"'
            << ",\"token_position\":" << item.context.token_position
            << ",\"absolute_position\":" << item.context.absolute_position
            << ",\"context_length\":" << item.context.context_length
            << ",\"token_id\":" << item.context.token_id
            << ",\"semantic_role\":\"" << json_escape(item.semantic_role) << '"'
            << ",\"record_kind\":\"" << json_escape(item.record_kind) << '"'
            << ",\"consumer_ordinals\":[";
        for (std::size_t i = 0; i < item.replay_consumers.size(); ++i) {
            if (i != 0) {
                json_stream_ << ',';
            }
            json_stream_ << item.replay_consumers[i].local_graph_ordinal;
        }
        json_stream_ << "],\"consumer_identities_sha256\":[";
        for (std::size_t i = 0; i < item.replay_consumers.size(); ++i) {
            if (i != 0) {
                json_stream_ << ',';
            }
            json_stream_
                << "{\"local_graph_ordinal\":"
                << item.replay_consumers[i].local_graph_ordinal
                << ",\"graph_identity_sha256\":\""
                << item.replay_consumers[i].graph_identity_sha256 << "\"}";
        }
        json_stream_ << "],\"source_index\":";
        if (item.replay_source_index < 0) {
            json_stream_ << "null";
        } else {
            json_stream_ << item.replay_source_index;
        }
        json_stream_
            << ",\"source_name\":\"" << json_escape(item.tensor.name) << '"'
            << ",\"source_operation\":\""
            << json_escape(item.tensor.operation) << '"'
            << ",\"source_dtype\":\"" << json_escape(item.tensor.dtype) << '"'
            << ",\"source_shape\":";
        append_array(json_stream_, item.tensor.shape);
        json_stream_ << ",\"source_byte_strides\":";
        append_array(json_stream_, item.tensor.strides);
        json_stream_
            << ",\"source_byte_count\":" << item.tensor.byte_count
            << ",\"source_identity_sha256\":";
        if (item.replay_source_identity_sha256.empty()) {
            json_stream_ << "null";
        } else {
            json_stream_ << '"' << item.replay_source_identity_sha256 << '"';
        }
        json_stream_
            << ",\"encoding\":\"" << json_escape(item.replay_encoding) << '"'
            << ",\"definition\":";
        if (item.replay_definition.empty()) {
            json_stream_ << "null";
        } else {
            json_stream_ << '"' << json_escape(item.replay_definition) << '"';
        }
        if (item.replay_attention_kv_extent < 0) {
            throw std::runtime_error(
                "replay-input record lacks the authenticated attention KV extent");
        }
        json_stream_
            << ",\"attention_kv_extent\":"
            << item.replay_attention_kv_extent
            << ",\"expected_per_token\":1"
            << ",\"payload_file\":\"replay_inputs.bin\""
            << ",\"payload_offset\":" << offset
            << ",\"payload_length\":" << item.payload.size()
            << ",\"payload_sha256\":\"" << payload_hash << '"'
            << ",\"graph_sha256\":\"" << item.graph_sha256 << '"'
            << ",\"capture_map_sha256\":\"" << item.capture_map_sha256
            << "\"}\n";
        stats_.payload_bytes_written += item.payload.size();
    }
    if (!json_stream_) {
        throw std::runtime_error("failed writing capture metadata");
    }
    ++stats_.records_written;
}

void bounded_writer::run() {
    try {
        while (true) {
            write_item item;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                not_empty_.wait(lock, [&] {
                    return aborted_ || !queue_.empty() || closing_;
                });
                if (aborted_) {
                    return;
                }
                if (queue_.empty() && closing_) {
                    break;
                }
                const std::size_t item_bytes = queue_.front().budget_bytes();
                item = std::move(queue_.front());
                queue_.pop_front();
                queued_bytes_ -= item_bytes;
                lock.unlock();
                not_full_.notify_all();
            }
            write_one(item);
        }

        json_stream_.flush();
        if (mode_ != writer_mode::enumerate) {
            binary_stream_.flush();
        }
        if (!json_stream_ ||
            (mode_ != writer_mode::enumerate && !binary_stream_)) {
            throw std::runtime_error("failed flushing writer output");
        }
    } catch (const std::exception & exception) {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = exception.what();
        not_full_.notify_all();
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = "unknown writer-thread failure";
        not_full_.notify_all();
    }
}

void bounded_writer::close_streams() {
    if (json_stream_.is_open()) {
        json_stream_.close();
    }
    if (binary_stream_.is_open()) {
        binary_stream_.close();
    }
}

bool bounded_writer::finish(std::string & error) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (joined_) {
            error = failure_;
            return failure_.empty() && !aborted_;
        }
        closing_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    joined_ = true;
    close_streams();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (aborted_ || !failure_.empty()) {
            error = !failure_.empty() ? failure_ : "writer aborted";
            return false;
        }
    }

    std::error_code rename_error;
    std::filesystem::rename(json_partial_path_, json_final_path_, rename_error);
    if (rename_error) {
        error =
            "cannot commit metadata file " + json_final_path_.string() + ": " +
            rename_error.message();
        return false;
    }
    if (mode_ != writer_mode::enumerate) {
        std::filesystem::rename(
            binary_partial_path_, binary_final_path_, rename_error);
        if (rename_error) {
            error =
                "cannot commit payload file " + binary_final_path_.string() + ": " +
                rename_error.message();
            return false;
        }
    }
    return true;
}

void bounded_writer::abort() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (joined_) {
            return;
        }
        aborted_ = true;
        queue_.clear();
        queued_bytes_ = 0;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    joined_ = true;
    close_streams();
}

writer_stats bounded_writer::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

std::string bounded_writer::failure_message() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return failure_;
}

} // namespace ranktrace
