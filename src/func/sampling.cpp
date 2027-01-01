#pragma once

template <typename T>
int argmax(int n, const T* logits) {
    int best = 0; 
    for (int i = 0; i < n; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }

    return best;
}
