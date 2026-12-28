#!/usr/bin/env sh
git submodule update --init --recursive

# Flags for whisper.cpp hardware acceleration, needs to be ran before uv sync
#GGML_CUDA=1
#WHISPER_COREML=1
GGML_VULKAN=1 # cross-platform, good default
#GGML_BLAS=1
uv sync