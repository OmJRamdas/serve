#pragma once
#include <cstddef>
#include <stdexcept>
#include <vector>

using std::size_t;

/*
 * KV cache: keys and values of every past token, for every layer.
 * Each is one flat array laid out [n_layers][seq_len][kv_dim], row-major.
 * Keys are stored after RoPE and are never rotated again; values are not
 * rotated. Allocated once at full size, so it never needs to grow.
 *
 * k(layer, pos) / v(layer, pos) return a pointer to the kv_dim floats of that
 * slot. Throws std::out_of_range if layer or pos is outside the cache.
 */
class kv_cache {
    private:
        size_t n_layers_, seq_len_, kv_dim_;
        std::vector<float> key_, value_;

        // Index of the first float of slot (layer, pos).
        size_t offset(size_t layer, size_t pos) const {
            if (layer >= n_layers_) {
                throw std::out_of_range("Layer exceeds n_layers");
            }
            if (pos >= seq_len_) {
                throw std::out_of_range("Position exceeds max seq_len");
            }
            return (layer * seq_len_ + pos) * kv_dim_;
        }

    public:
        kv_cache(size_t n_layers, size_t seq_len, size_t kv_dim)
            :   n_layers_(n_layers),
                seq_len_(seq_len),
                kv_dim_(kv_dim),
                key_(n_layers * seq_len * kv_dim),
                value_(n_layers * seq_len * kv_dim) {}

        float* k(size_t layer, size_t pos) {
            return key_.data() + offset(layer, pos);
        }
        float* v(size_t layer, size_t pos) {
            return value_.data() + offset(layer, pos);
        }
        const float* k(size_t layer, size_t pos) const {
            return key_.data() + offset(layer, pos);
        }
        const float* v(size_t layer, size_t pos) const {
            return value_.data() + offset(layer, pos);
        }
};
