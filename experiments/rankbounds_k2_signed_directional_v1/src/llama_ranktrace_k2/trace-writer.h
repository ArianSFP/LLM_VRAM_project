#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ranktrace {

enum class writer_mode {
    enumerate,
    capture,
    replay_inputs,
};

struct source_snapshot {
    std::string name;
    std::string operation;
    std::string dtype;
    std::array<std::int64_t, 4> shape{};
    std::array<std::uint64_t, 4> strides{};
};

struct tensor_snapshot {
    std::uint64_t callback_ask_ordinal = 0;
    std::string name;
    std::string operation;
    std::string operation_description;
    std::string dtype;
    std::array<std::int64_t, 4> shape{};
    std::array<std::uint64_t, 4> strides{};
    std::vector<source_snapshot> sources;
    std::int64_t byte_count = 0;
    std::int32_t flags = 0;
    int layer = -1;
    std::string layer_association = "unknown";
    bool contiguous = false;
    bool contiguous_rows = false;
    bool is_view = false;
    bool graph_composite_or_fused_candidate = false;
    std::string fusion_classification = "ordinary_graph_op";
};

struct capture_context {
    std::string sample_id;
    std::string sequence_id;
    std::string prompt_domain;
    std::int64_t token_position = -1;
    std::int64_t absolute_position = -1;
    std::int64_t context_length = -1;
    std::int32_t token_id = -1;
};

struct replay_consumer_identity {
    std::uint64_t local_graph_ordinal = 0;
    std::string graph_identity_sha256;
};

struct write_item {
    tensor_snapshot tensor;
    capture_context context;
    std::string semantic_role;
    std::vector<std::uint8_t> payload;
    std::string record_kind;
    std::vector<replay_consumer_identity> replay_consumers;
    int replay_source_index = -1;
    std::string replay_source_identity_sha256;
    std::string replay_encoding;
    std::string replay_definition;
    std::int64_t replay_attention_kv_extent = -1;
    std::string graph_sha256;
    std::string capture_map_sha256;

    std::size_t budget_bytes() const;
};

struct writer_stats {
    std::uint64_t records_written = 0;
    std::uint64_t payload_bytes_written = 0;
    std::uint64_t queue_stall_count = 0;
    std::uint64_t queue_stall_nanoseconds = 0;
    std::uint64_t dropped_record_count = 0;
    std::size_t peak_queue_items = 0;
    std::size_t peak_queue_bytes = 0;
};

class bounded_writer {
public:
    bounded_writer(
        const std::filesystem::path & output_directory,
        writer_mode mode,
        std::size_t max_queue_items,
        std::size_t max_queue_bytes);

    bounded_writer(const bounded_writer &) = delete;
    bounded_writer & operator=(const bounded_writer &) = delete;

    ~bounded_writer();

    // Blocks when either queue bound is full. It never drops a record.
    bool enqueue(write_item item, std::string & error);

    // Commits immutable final files only after a successful drain.
    bool finish(std::string & error);
    void abort();

    writer_stats stats() const;
    std::string failure_message() const;

private:
    void run();
    void write_one(const write_item & item);
    void close_streams();

    std::filesystem::path output_directory_;
    std::filesystem::path json_partial_path_;
    std::filesystem::path json_final_path_;
    std::filesystem::path binary_partial_path_;
    std::filesystem::path binary_final_path_;
    writer_mode mode_;
    std::size_t max_queue_items_;
    std::size_t max_queue_bytes_;

    mutable std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<write_item> queue_;
    std::size_t queued_bytes_ = 0;
    bool closing_ = false;
    bool aborted_ = false;
    bool joined_ = false;
    std::string failure_;
    writer_stats stats_;

    std::ofstream json_stream_;
    std::ofstream binary_stream_;
    std::thread thread_;
};

std::string json_escape(const std::string & value);
std::string tensor_snapshot_json(const tensor_snapshot & tensor);

} // namespace ranktrace
