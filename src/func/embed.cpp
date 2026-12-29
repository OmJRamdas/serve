#include <cstddef>
#include <vector>
#include <stdexcept>
#include "../weights/weights.hpp"
#include "../config.hpp"
using std::size_t; 


/*
 * returns copy of the embedding row for the token_id length config.dim
 * */
template <typename T>
std::vector<T> embed(const int token_id, const Weights<T>& weight, const Config& config) {

    const T* token_embedding = weight.token_embedding;
    
    const int vocab_size = config.vocab_size;
    const int dim = config.dim;

    if (token_id < 0 || token_id >= vocab_size) {
        throw std::out_of_range("embed id out of range");
    }

    const T* row = token_embedding + static_cast<size_t>(token_id) * dim;
    return std::vector<T>(row, row + dim);
}
