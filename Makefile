CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
CPPFLAGS += -Isrc -MMD -MP

BIN       = build/run
DEBUG_BIN = build/run-debug
SRC       = src/run.cpp

MODEL  ?= data/stories260K.bin
TOK    ?= data/tok512.bin
PROMPT ?= Once upon a time
STEPS  ?= 200

MODEL_URL = https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K

.PHONY: all run debug data clean
.DELETE_ON_ERROR:

# Build the engine (default target).
all: $(BIN)

$(BIN): $(SRC) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

# Slow build with AddressSanitizer and UBSan, for hunting memory bugs.
debug: $(DEBUG_BIN)

$(DEBUG_BIN): $(SRC) | build
	$(CXX) -std=c++17 -g -O0 -Wall -Wextra -fsanitize=address,undefined $(CPPFLAGS) $< -o $@

build:
	mkdir -p build

# Download the model and tokenizer (they are not stored in the repo).
data: data/stories260K.bin data/tok512.bin

data/stories260K.bin data/tok512.bin:
	mkdir -p data
	curl -fL -o $@ $(MODEL_URL)/$(@F)

# Example: make run PROMPT="The cat" STEPS=100
run: $(BIN) $(MODEL) $(TOK)
	./$(BIN) $(MODEL) $(TOK) "$(PROMPT)" $(STEPS)

clean:
	rm -f $(BIN) $(DEBUG_BIN) build/*.d

# Rebuild when a header changes (dependency files written by -MMD).
-include $(wildcard build/*.d)
