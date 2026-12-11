#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splendor_leaf_cache {

namespace py = pybind11;

// Exact, bounded FIFO cache for one owner's native leaf rows.  A key contains
// the inference identity, source width, every meaningful FP32 feature byte and
// the corresponding mask bytes.  Candidate-tail padding is deliberately left
// out of the payload; callers include the source width in the identity as a
// conservative cross-width barrier.
class NativeLeafCache {
    struct Key {
        std::string identity;
        uint32_t width = 0;
        std::string floats;
        std::string masks;

        bool operator==(const Key& other) const {
            return width == other.width && identity == other.identity &&
                   floats == other.floats && masks == other.masks;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& key) const {
            uint64_t value = 1469598103934665603ULL;
            auto mix = [&](const void* data, size_t count) {
                const uint8_t* bytes = static_cast<const uint8_t*>(data);
                for (size_t index = 0; index < count; ++index) {
                    value ^= bytes[index];
                    value *= 1099511628211ULL;
                }
            };
            const uint64_t width = key.width;
            mix(key.identity.data(), key.identity.size());
            mix(&width, sizeof(width));
            mix(key.floats.data(), key.floats.size());
            mix(key.masks.data(), key.masks.size());
            return static_cast<size_t>(value ^ (value >> 32));
        }
    };

    using Result = std::vector<float>;
    using EntryMap = std::unordered_map<Key, Result, KeyHash>;

    size_t capacity_rows_ = 0;
    EntryMap entries_;
    std::deque<Key> fifo_;

    size_t logical_rows_ = 0;
    size_t unique_rows_ = 0;
    size_t miss_rows_ = 0;
    size_t same_batch_duplicate_rows_ = 0;
    size_t existing_cache_hit_rows_ = 0;
    size_t result_width_ = 0;
    std::vector<Key> unique_keys_;
    std::vector<size_t> miss_key_indices_;
    std::vector<int64_t> row_sources_;
    std::vector<Result> existing_results_;

    static void require_array(const py::array& array, size_t elements,
                              const char* label) {
        if (!(array.flags() & py::array::c_style)) {
            throw std::invalid_argument(std::string(label) + " must be contiguous");
        }
        if (size_t(array.size()) < elements) {
            throw std::invalid_argument(std::string(label) + " is too short");
        }
    }

    Key make_key(const float* float_row, const uint8_t* mask_row, size_t width,
                 size_t float_stride, size_t mask_stride, size_t state_float_count,
                 size_t candidate_mask_offset, size_t action_dim,
                 const std::string& identity) const {
        size_t candidate_count = 0;
        size_t float_count = float_stride;
        size_t mask_count = mask_stride;
        if (action_dim != 0) {
            if (candidate_mask_offset > mask_stride || width > mask_stride - candidate_mask_offset) {
                throw std::invalid_argument("candidate mask span exceeds row stride");
            }
            const uint8_t* candidate_mask = mask_row + candidate_mask_offset;
            for (size_t index = 0; index < width; ++index) {
                if (candidate_mask[index] != 0) candidate_count = index + 1;
            }
            if (state_float_count > float_stride ||
                    candidate_count > (float_stride - state_float_count) / action_dim) {
                throw std::invalid_argument("candidate float span exceeds row stride");
            }
            float_count = state_float_count + candidate_count * action_dim;
            mask_count = candidate_mask_offset + candidate_count;
        }
        Key key;
        key.identity = identity;
        key.width = static_cast<uint32_t>(width);
        key.floats.assign(reinterpret_cast<const char*>(float_row),
                          float_count * sizeof(float));
        key.masks.assign(reinterpret_cast<const char*>(mask_row), mask_count);
        return key;
    }

    void reset_batch() {
        logical_rows_ = unique_rows_ = miss_rows_ = 0;
        same_batch_duplicate_rows_ = existing_cache_hit_rows_ = 0;
        unique_keys_.clear();
        miss_key_indices_.clear();
        row_sources_.clear();
        existing_results_.clear();
    }

    void evict_one() {
        if (fifo_.empty()) return;
        auto it = entries_.find(fifo_.front());
        if (it != entries_.end()) entries_.erase(it);
        fifo_.pop_front();
    }

    void commit_misses(const float* fused_rows) {
        for (size_t miss = 0; miss < miss_rows_; ++miss) {
            const Key& key = unique_keys_[miss_key_indices_[miss]];
            while (entries_.size() >= capacity_rows_) evict_one();
            auto inserted = entries_.emplace(key, Result());
            if (inserted.second) fifo_.push_back(inserted.first->first);
            Result& target = inserted.first->second;
            target.resize(result_width_);
            std::memcpy(target.data(), fused_rows + miss * result_width_,
                        result_width_ * sizeof(float));
        }
    }

    void copy_policy_row(float* target, const float* fused) const {
        std::memcpy(target, fused, result_width_ * sizeof(float));
    }

public:
    explicit NativeLeafCache(size_t capacity_rows) : capacity_rows_(capacity_rows) {
        if (capacity_rows_ == 0) throw std::invalid_argument("leaf cache capacity must be positive");
    }

    py::dict prepare(
        py::array_t<float, py::array::c_style> floats,
        py::array_t<bool, py::array::c_style> masks,
        py::array_t<int32_t, py::array::c_style> widths,
        size_t rows, size_t float_stride, size_t mask_stride,
        size_t state_float_count, size_t candidate_mask_offset,
        size_t action_dim, size_t result_width, std::string identity) {
        if (rows == 0) throw std::invalid_argument("leaf cache prepare requires rows");
        if (float_stride == 0 || mask_stride == 0 || result_width == 0) {
            throw std::invalid_argument("leaf cache row and result strides must be positive");
        }
        require_array(floats, rows * float_stride, "float staging");
        require_array(masks, rows * mask_stride, "mask staging");
        if (widths.ndim() != 1 || size_t(widths.shape(0)) != rows) {
            throw std::invalid_argument("row widths must have one entry per row");
        }

        reset_batch();
        logical_rows_ = rows;
        result_width_ = result_width;
        float* float_base = floats.mutable_data();
        uint8_t* mask_base = reinterpret_cast<uint8_t*>(masks.mutable_data());
        const int32_t* width_data = widths.data();
        std::unordered_map<size_t, std::vector<size_t>> batch_seen;
        std::vector<size_t> miss_source_rows;
        std::vector<int64_t> unique_sources;

        row_sources_.reserve(rows);
        unique_keys_.reserve(rows);
        miss_key_indices_.reserve(rows);
        miss_source_rows.reserve(rows);
        unique_sources.reserve(rows);
        for (size_t row = 0; row < rows; ++row) {
            const int32_t signed_width = width_data[row];
            if (signed_width < 0 || size_t(signed_width) > mask_stride ||
                    size_t(signed_width) > float_stride) {
                throw std::invalid_argument("row width exceeds the packed row stride");
            }
            const size_t width = size_t(signed_width);
            Key key = make_key(float_base + row * float_stride,
                               mask_base + row * mask_stride, width,
                               float_stride, mask_stride, state_float_count,
                               candidate_mask_offset, action_dim, identity);
            const size_t hash = KeyHash{}(key);
            int64_t source = -1;
            bool duplicate = false;
            auto seen = batch_seen.find(hash);
            if (seen != batch_seen.end()) {
                for (size_t index : seen->second) {
                    if (unique_keys_[index] == key) {
                        source = unique_sources[index];
                        duplicate = true;
                        ++same_batch_duplicate_rows_;
                        break;
                    }
                }
            }
            if (!duplicate) {
                ++unique_rows_;
                auto cached = entries_.find(key);
                if (cached != entries_.end()) {
                    ++existing_cache_hit_rows_;
                    source = -static_cast<int64_t>(existing_results_.size()) - 1;
                    existing_results_.push_back(cached->second);
                } else {
                    source = static_cast<int64_t>(miss_rows_);
                    miss_key_indices_.push_back(unique_keys_.size());
                    miss_source_rows.push_back(row);
                    ++miss_rows_;
                }
                const size_t unique_index = unique_keys_.size();
                unique_keys_.push_back(std::move(key));
                unique_sources.push_back(source);
                batch_seen[hash].push_back(unique_index);
            }
            row_sources_.push_back(source);
        }

        // Stable compaction is overlap-safe because each miss destination is at
        // or before its source and processed in ascending order.  The transfer
        // therefore forwards exactly the miss prefix while row_sources_ scatters
        // every logical row back into its original position.
        for (size_t miss = 0; miss < miss_rows_; ++miss) {
            const size_t source = miss_source_rows[miss];
            if (source == miss) continue;
            std::memmove(float_base + miss * float_stride,
                         float_base + source * float_stride,
                         float_stride * sizeof(float));
            std::memmove(mask_base + miss * mask_stride,
                         mask_base + source * mask_stride,
                         mask_stride);
        }

        size_t key_bytes = 0;
        for (const Key& key : unique_keys_) {
            key_bytes += key.identity.size() + key.floats.size() + key.masks.size();
        }
        py::dict result;
        result["logical_rows"] = logical_rows_;
        result["unique_rows"] = unique_rows_;
        result["miss_rows"] = miss_rows_;
        result["same_batch_duplicate_rows"] = same_batch_duplicate_rows_;
        result["existing_cache_hit_rows"] = existing_cache_hit_rows_;
        result["cached_rows_before"] = entries_.size();
        result["batch_key_bytes"] = key_bytes;
        return result;
    }

    void restore_policy_fused(py::object miss, py::array_t<float, py::array::c_style> output) {
        if (result_width_ < 2) throw std::logic_error("policy restore requires width plus value");
        if (output.ndim() != 2 || size_t(output.shape(0)) != logical_rows_ ||
                size_t(output.shape(1)) != result_width_) {
            throw std::invalid_argument("policy cache output must have (logical, width + 1) shape");
        }
        py::array_t<float, py::array::c_style> miss_array;
        const float* miss_rows = nullptr;
        if (miss_rows_ != 0) {
            miss_array = py::array_t<float, py::array::c_style>(miss);
            if (miss_array.ndim() != 2 || size_t(miss_array.shape(1)) != result_width_ ||
                    size_t(miss_array.shape(0)) < miss_rows_) {
                throw std::invalid_argument("policy cache misses must have (miss, width + 1) shape");
            }
            miss_rows = miss_array.data();
        } else if (!miss.is_none()) {
            miss_array = py::array_t<float, py::array::c_style>(miss);
            if (size_t(miss_array.size()) != 0) {
                throw std::invalid_argument("all-hit policy cache restore takes no miss rows");
            }
        }
        float* target = output.mutable_data();
        for (size_t row = 0; row < logical_rows_; ++row) {
            const int64_t source = row_sources_[row];
            float* destination = target + row * result_width_;
            if (source >= 0) {
                copy_policy_row(destination, miss_rows + size_t(source) * result_width_);
            } else {
                const size_t cached = size_t(-source - 1);
                std::memcpy(destination, existing_results_[cached].data(),
                            result_width_ * sizeof(float));
            }
        }
        if (miss_rows_ != 0) commit_misses(miss_rows);
        reset_batch();
    }

    void restore_policy_parts(py::array_t<float, py::array::c_style> logits,
                              py::array_t<float, py::array::c_style> values,
                              py::array_t<float, py::array::c_style> output) {
        if (result_width_ < 2) throw std::logic_error("policy restore requires width plus value");
        const size_t width = result_width_ - 1;
        if (output.ndim() != 2 || size_t(output.shape(0)) != logical_rows_ ||
                size_t(output.shape(1)) != result_width_) {
            throw std::invalid_argument("policy cache output must have (logical, width + 1) shape");
        }
        if (values.ndim() != 1 || size_t(values.shape(0)) < miss_rows_ ||
                logits.ndim() != 2 || size_t(logits.shape(0)) < miss_rows_ ||
                size_t(logits.shape(1)) != width) {
            throw std::invalid_argument("policy cache parts do not match miss rows");
        }
        std::vector<float> fused(miss_rows_ * result_width_);
        for (size_t row = 0; row < miss_rows_; ++row) {
            std::memcpy(fused.data() + row * result_width_, logits.data() + row * width,
                        width * sizeof(float));
            fused[row * result_width_ + width] = values.data()[row];
        }
        float* target = output.mutable_data();
        for (size_t row = 0; row < logical_rows_; ++row) {
            const int64_t source = row_sources_[row];
            float* destination = target + row * result_width_;
            if (source >= 0) {
                copy_policy_row(destination, fused.data() + size_t(source) * result_width_);
            } else {
                const size_t cached = size_t(-source - 1);
                std::memcpy(destination, existing_results_[cached].data(),
                            result_width_ * sizeof(float));
            }
        }
        if (miss_rows_ != 0) commit_misses(fused.data());
        reset_batch();
    }

    void restore_value(py::object miss, py::array_t<float, py::array::c_style> output) {
        if (result_width_ != 1) throw std::logic_error("value restore requires scalar results");
        if (output.ndim() != 1 || size_t(output.shape(0)) != logical_rows_) {
            throw std::invalid_argument("value cache output must have one entry per logical row");
        }
        py::array_t<float, py::array::c_style> miss_array;
        const float* miss_rows = nullptr;
        if (miss_rows_ != 0) {
            miss_array = py::array_t<float, py::array::c_style>(miss);
            if (miss_array.ndim() != 1 || size_t(miss_array.shape(0)) < miss_rows_) {
                throw std::invalid_argument("value cache misses must have one entry per miss row");
            }
            miss_rows = miss_array.data();
        } else if (!miss.is_none()) {
            miss_array = py::array_t<float, py::array::c_style>(miss);
            if (size_t(miss_array.size()) != 0) {
                throw std::invalid_argument("all-hit value cache restore takes no miss rows");
            }
        }
        float* target = output.mutable_data();
        for (size_t row = 0; row < logical_rows_; ++row) {
            const int64_t source = row_sources_[row];
            if (source >= 0) {
                target[row] = miss_rows[size_t(source)];
            } else {
                target[row] = existing_results_[size_t(-source - 1)][0];
            }
        }
        if (miss_rows_ != 0) commit_misses(miss_rows);
        reset_batch();
    }

    py::dict stats() const {
        size_t result_floats = 0;
        size_t key_bytes = 0;
        for (const auto& item : entries_) {
            result_floats += item.second.size();
            key_bytes += item.first.identity.size() + item.first.floats.size() +
                         item.first.masks.size();
        }
        py::dict result;
        result["capacity_rows"] = capacity_rows_;
        result["cached_rows"] = entries_.size();
        result["cached_result_bytes"] = result_floats * sizeof(float);
        result["cached_key_bytes"] = key_bytes;
        return result;
    }
};

}  // namespace splendor_leaf_cache
