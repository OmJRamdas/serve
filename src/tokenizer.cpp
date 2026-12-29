#include <vector>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <string>
#include "config.hpp"
#include <fstream>
#include <stdexcept>

class tokenizer {
    private:
        std::vector<std::string> vocab;
        std::unordered_map<std::string, int> token_to_id;
        std::vector<float> scores;
    
    public:
        tokenizer(const Config& config, const std::string& filename);
        ~tokenizer() {return;};
        std::string decoder(int id) const; 
        std::vector<int> encoder(const std::string& text) const;
        std::vector<int> split_chars(const std::string& text) const;
        int joined_id(int left, int right) const;
        int best_pair(const std::vector<int>& ids) const;
};

tokenizer::tokenizer(const Config& config, const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Couldn't load " + filename);        
    }

    auto read = [&](void* dst, std::size_t bytes) {
        if(!file.read(static_cast<char*>(dst), bytes))
            throw std::runtime_error("truncated tokenizer filel: " + std::string(filename));
    };

    std::int32_t max_len = 0;
    read(&max_len, sizeof(max_len));

    const int vocab_size = config.vocab_size;

    vocab.resize(vocab_size);
    scores.resize(vocab_size);

    for (int id = 0; id < vocab_size; id++) {
        int32_t len = 0;
        read(&scores[id], sizeof(float));
        read(&len, sizeof(len));
        if (len < 0 || len > max_len)
            throw std::runtime_error("bad token length in " + filename);
        vocab[id].resize(len);
        read(vocab[id].data(), len);
        token_to_id[vocab[id]] = id;
    }
}

std::string tokenizer::decoder(int id) const {
    const std::string& token = vocab.at(id);

    if(token.size() == 6 && token.compare(0,3,"<0x") == 0 && token.back() == '>') {
        return std::string(1, static_cast<char>(std::stoi(token.substr(3,2), nullptr, 16)));
    }
    return vocab.at(id);
}

std::vector<int> tokenizer::split_chars(const std::string& text) const {
    std::vector<int> output; 
    output.reserve(text.size());
    
    for (std::size_t i = 0; i < text.size();) {
        // one UTF-8 character: a lead byte plus any 10xxxxxx bytes
        std::size_t end = i + 1;
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) {
            end++;
        }

        auto it = token_to_id.find(text.substr(i, end - i));
        if (it != token_to_id.end()) {
            output.push_back(it->second);
        } else {
            // not a token: one <0xNN> byte token per byte
            for (std::size_t j = i; j < end; j++) {
                char buf[7];
                std::snprintf(buf, sizeof buf, "<0x%02X>", static_cast<unsigned char>(text[j]));
                output.push_back(token_to_id.at(buf));
            }
        }
        i = end;
    }
    return output;
}

int tokenizer::joined_id(int left, int right) const { 
    std::string comb = vocab[left] + vocab[right]; 

    int token_id = -1;
    auto it = token_to_id.find(comb);
    if (it != token_to_id.end()) { 
        token_id = it->second;
    }
    return token_id;
}

int tokenizer::best_pair(const std::vector<int> &ids) const {
    size_t len = ids.size(); 
    
    int best_i = -1;
    float best_score = 0;
        
    for (size_t i = 0; i + 1 < len; i++) {
        int id = joined_id(ids[i], ids[i+1]);
        
        if (id != -1) {
            if (best_i == -1 || scores[id] > best_score) {
                best_score = scores[id];
                best_i = i;
            }
        }
    }

    return best_i;
}


std::vector<int> tokenizer::encoder(const std::string& token) const {
    std::vector<int> output = split_chars(token);

    // Leading space
    if (!token.empty()) {
        output.insert(output.begin(), token_to_id.at(" "));
    }

    while (true) {
        int merge_id = best_pair(output);
        if (merge_id == -1) {
            break;
        }

        output[merge_id] = joined_id(output[merge_id], output[merge_id+1]);
        output.erase(output.begin() + merge_id + 1);
    }

    output.insert(output.begin(), 1); // BOS
    return output;
}


