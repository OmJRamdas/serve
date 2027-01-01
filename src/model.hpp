#pragma once
#include <cstdlib>
#include <vector>
#include "config.hpp"
#include "func/mlp.cpp"
#include "kv_cache.hpp"
#include "weights/weights.hpp"
#include "func/embed.cpp"
#include "func/attention.cpp"
#include "func/math.cpp"
#include "func/mlp.cpp"

template <typename T>
class transformer {
    private:
        Config config_;

        const Weights<T>& weights_;
        kv_cache cache_;
        std::vector<T> x_, xb_, q_, attn_, score_, h1_, h3_, logits_;

        static size_t kv_dim(const Config& c) {
            return size_t(c.n_kv_heads) * (c.dim / c.n_heads);
        }

    public:
        transformer(const Config& config, const Weights<T>& weights)
            : config_(config),
              weights_(weights),
              cache_(config.n_layers, config.seq_len, kv_dim(config)),
              x_(config.dim),
              xb_(config.dim),
              q_(config.dim), 
              attn_(config.dim),
              score_(config.seq_len),
              h1_(config.hidden_dim),
              h3_(config.hidden_dim),
              logits_(std::abs(config.vocab_size)) {}

        const Config& config() const { return config_; }

        const T* forward(int token, size_t pos) {
            x_ = embed(token, weights_, config_);

            const size_t dim = static_cast<size_t>(config_.dim); 
            for (size_t l = 0; l < static_cast<size_t>(config_.n_layers); l++) {
                rmsnorm(1, config_.dim, x_.data(), weights_.rms_att + l * config_.dim, xb_.data());
                
                const size_t head_dim = static_cast<size_t>(dim / static_cast<size_t>(config_.n_heads));
                const size_t kv_d = kv_dim(config_);

                T* k = cache_.k(l, pos);
                T* v = cache_.v(l, pos); 

                matmul(dim, dim, 1, weights_.wq + l * dim * dim, xb_.data(), q_.data());
                matmul(kv_d, dim, 1, weights_.wk + l * kv_d * dim, xb_.data(), k);
                matmul(kv_d, dim, 1, weights_.wv + l * kv_d * dim, xb_.data(), v);
                
                RoPE(pos, head_dim, (size_t) config_.n_heads, (size_t) config_.n_kv_heads, q_.data(), k);


                attention(l, pos, (size_t) config_.n_heads, (size_t)config_.n_kv_heads, head_dim, q_.data(), cache_, score_.data(), attn_.data());

                matmul(dim, dim, 1, weights_.wo + l * dim * dim, attn_.data(), xb_.data());
                residual_add(dim, x_.data(), xb_.data());

                // MLP
                const size_t hidden_dim = static_cast<size_t>(config_.hidden_dim); 
                const T* w1 = weights_.w1 + l * hidden_dim * dim;
                const T* w2 = weights_.w2 + l * dim * hidden_dim;
                const T* w3 = weights_.w3 + l * hidden_dim * dim; 
                swiglu_mlp(dim, (size_t) hidden_dim, weights_.rms_ffn + l * config_.dim, w1, w2, w3, x_.data(), xb_.data(), h1_.data(), h3_.data());

        }
        

        // Final norm
        rmsnorm(1, dim, x_.data(), weights_.rms_final, xb_.data());

        // Logits
        const size_t vocab = static_cast<size_t>(std::abs(config_.vocab_size));
        
        // Sample
        matmul(vocab, dim, 1, weights_.wcls, xb_.data(), logits_.data());

        return logits_.data();
    }
};
