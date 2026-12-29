# Introduction

Another inference engine?

## Building blocks
- [X] matmul
- [X] bias add, ReLU
- [X] XOR MLP passes
- [X] softmax
- [X] load weights from file
- [X] tokenizer
- [X] embedding lookup
- [X] RMSNorm
- [ ] RoPE (position encoding)
- [ ] multi-head attention (grouped-query)
- [ ] SiLU and SwiGLU MLP
- [ ] transformer block and full forward pass
- [ ] sampling (greedy, then temperature)
- [ ] KV cache
- [ ] batching

## Test models

### XOR MLP

    h = relu(x W1 + b1)
    y = h W2

    W1 = [1 1]    b1 = [0 -1]    W2 = [ 1]
         [1 1]                        [-2]

| Input `x` | Expected `y` |
|-----------|--------------|
| [0, 0]    | 0            |
| [0, 1]    | 1            |
| [1, 0]    | 1            |
| [1, 1]    | 0            |

### TinyStories `stories260K`

A very small Llama-style language model.

- Reference code: [karpathy/llama2.c](https://github.com/karpathy/llama2.c)
- Weights: [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas)
