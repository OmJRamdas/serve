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
- [X] RoPE (position encoding)
- [X] multi-head attention (grouped-query)
- [X] SiLU and SwiGLU MLP
- [X] transformer block and full forward pass
- [ ] sampling
- [X] KV cache

### TinyStories `stories260K`

A very small Llama-style language model.

- Reference code: [karpathy/llama2.c](https://github.com/karpathy/llama2.c)
- Weights: [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas)
