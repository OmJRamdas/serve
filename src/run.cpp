#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "model.hpp"
#include "weights/weights.hpp"
#include "tokenizer.cpp"
#include "func/sampling.cpp"
#include <algorithm>

int main (int argc, char** argv) {

    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.bin> <token.bin> <prompt> [steps]" << std::endl;
        return 1;
    }
    
    Config config;
    Weights<float> weights;
    
    const char* path = argv[1];
    const char* tok_path = argv[2];
    const char* text = argc > 3 ? argv[3] : "";
    
    if (!weight_loader<float>(path, config, weights)) {
        std::cerr << "Could not load weights" << std::endl;
        return 1;
    }
    
    int steps = 256;
    if (argc > 4) steps = std::atoi(argv[4]);


    try {
        tokenizer tok = tokenizer(config, tok_path);
        std::vector<int> prompt = tok.encoder(text);
        transformer<float> model = transformer<float>(config, weights);

        steps = std::min(steps, config.seq_len);

        int token = 1;

        for (int i = 0; i < steps; i++) {
            const float* logits = model.forward(token, i);
            int next = 1;
            if (i + 1 < static_cast<int>(prompt.size())) {
                next = prompt[i+1];
            } else {
                next = argmax<float>(config.vocab_size, logits);
            }

            if (next == 1) break;
            
            std::string piece = tok.decoder(next);

    
    
            if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>') {
                const int byte = std::stoi(piece.substr(3, 2), nullptr, 16);
                piece = std::string(1, static_cast<char>(byte));
            }

            std::cout << piece << std::flush;
            token = next;
        }

        std::cout << std::endl; 

    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    free_weight_mapping(weights);
    return 0;
}
