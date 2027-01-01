# serve

Another inference engine? A learning project to go from-scratch LLM inference engine. It loads a
Llama-style checkpoint, tokenizes a prompt and generates text, using no ML libraries. It runs
Karpathy's [`stories260K`](https://huggingface.co/karpathy/tinyllamas) TinyStories model.

```
$ ./build/run data/stories260K.bin data/tok512.bin "The cat" 25
 The cat and a boy were playing in the park. They liked to play with the
```

## Requirements

A C++17 compiler (g++ or clang++), `make`, and `curl`. Linux or macOS (the weights are loaded with `mmap`).

## Build and run

```
make          # builds build/run
make data     # downloads stories260K.bin and tok512.bin into data/
make run      # generates a story with the default prompt
```

Choose your own prompt and length:

```
make run PROMPT="Once upon a time" STEPS=100
```

Or call the binary directly:

```
./build/run <model.bin> <tokenizer.bin> "<prompt>" [steps]
```

- `prompt`: the text to continue. Use `""` to start from scratch.
- `steps`: maximum number of tokens, prompt included. Default 256, capped at the model's context length (512).

Generation is greedy, so the same prompt always gives the same output. The model files are not in
this repository; `make data` fetches them. `make debug` builds `build/run-debug` with
AddressSanitizer and UBSan, and `make clean` removes the build output.

## How it works

| File | What it does |
|---|---|
| `src/run.cpp` | Command line, prompt prefill, and the generation loop |
| `src/model.hpp` | `transformer`: the forward pass for one token; owns the KV cache and scratch buffers |
| `src/kv_cache.hpp` | Per-layer key/value cache |
| `src/tokenizer.cpp` | BPE tokenizer: loads the vocabulary, encodes and decodes |
| `src/weights/weights.hpp` | Memory-maps a llama2.c checkpoint and points each tensor into it |
| `src/config.hpp` | The 28-byte checkpoint header |
| `src/func/` | The building blocks: matmul, bias, activations, softmax, RMSNorm, RoPE, attention, SwiGLU MLP, embedding, sampling |

## How this was built

I wrote this engine myself to learn how LLM inference works, using Karpathy's llama2.c as the
reference for the checkpoint format and architecture. The core code is mine: matmul, activations,
softmax, RMSNorm, RoPE, attention, the KV cache, the tokenizer, the weight loader, the forward pass
and the generation loop. I used Claude (via Claude Code) as a tutor and reviewer: it explained the
concepts, reviewed my code and found bugs, wrote the tests, and wrote some snippets and fixes when
I asked for them. The model weights are not my work.

## Credits and license

- [karpathy/llama2.c](https://github.com/karpathy/llama2.c): the reference implementation and checkpoint format.
- [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas): the `stories260K` weights and tokenizer.
  They are not included here; check their terms before redistributing them.

The code in this repository is released under the [MIT License](LICENSE).
