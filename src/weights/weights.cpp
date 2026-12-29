#include <cstdio>
#include <cmath>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include "weights.hpp"


template <typename T>
bool weight_loader(const char* path, Config& config, Weights<T>& weight) {

    FILE* fd;
    fd = fopen(path, "rb");

    if (fd == nullptr) { 
        std::fprintf(stderr, "Couldn't open file %s\n", path); 
        return false;
    }

    if (std::fread(&config, sizeof(Config), 1, fd) != 1) {
        std::fprintf(stderr, "Couldn't read file %s\n", path);
        return false;
    }

    bool shared_weights = config.vocab_size > 0 ? true : false; 
    config.vocab_size = std::abs(config.vocab_size);
    
    fseek(fd, 0, SEEK_END);
    size_t file_size = std::ftell(fd); 

    fclose(fd);
    
    int fdw = open(path, O_RDONLY); 
    if (fdw == -1) { 
        std::fprintf(stderr, "Couldn't open file %s\n", path);
        return false;
    }

    weight.mapping_size = static_cast<size_t>(file_size);

    weight.mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fdw, 0);
    if (weight.mapping == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed\n");
        close(fdw);
        return false; 
    }
    close(fdw);

    if (!memory_map_weights(weight, config, shared_weights)) {
        munmap(weight.mapping, weight.mapping_size);
        return false;
    }

    return true;
}

template <typename T>
void free_weight_mapping(Weights<T>& weight) {
    munmap(weight.mapping, weight.mapping_size);
}

// Points every tensor in `weight` at its place inside the mapping, in file order.
// Returns false if the sizes computed from `config` don't end exactly at the end of the file.
template <typename T>
bool memory_map_weights(Weights<T>& weight, const Config& config, bool shared_weights) {
    size_t dim      = config.dim;
    size_t hidden   = config.hidden_dim;
    size_t L        = config.n_layers;
    size_t vocab    = config.vocab_size;
    size_t head_dim = config.dim / config.n_heads;

    const char* base = static_cast<const char*>(weight.mapping);
    const T* p = reinterpret_cast<const T*>(base + sizeof(Config));   // skip the header

    weight.token_embedding = p;  p += vocab * dim;
    weight.rms_att         = p;  p += L * dim;
    weight.wq              = p;  p += L * dim * (config.n_heads * head_dim);
    weight.wk              = p;  p += L * dim * (config.n_kv_heads * head_dim);
    weight.wv              = p;  p += L * dim * (config.n_kv_heads * head_dim);
    weight.wo              = p;  p += L * (config.n_heads * head_dim) * dim;
    weight.rms_ffn         = p;  p += L * dim;
    weight.w1              = p;  p += L * dim * hidden;
    weight.w2              = p;  p += L * hidden * dim;
    weight.w3              = p;  p += L * dim * hidden;
    weight.rms_final       = p;  p += dim;

    p += config.seq_len * head_dim / 2;   // skip RoPE table (cos)
    p += config.seq_len * head_dim / 2;   // skip RoPE table (sin)

    weight.wcls = shared_weights ? weight.token_embedding : p;
    if (!shared_weights) p += vocab * dim;

    // must land exactly at the end of the file
    if (reinterpret_cast<const char*>(p) != base + weight.mapping_size) {
        std::fprintf(stderr, "weights size mismatch\n");
        return false;
    }
    return true;
}





