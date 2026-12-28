# Easy STTTS

An easy-to-use speech-to-text-to-speech pipeline for near real-time speech synthesis.

Still very much a work in progress, but barely usable. Tested on linux with pipewire, and vulkan acceleration with an NVIDIA gpu.

## Installation

Required packages: uv, vulkan-headers (TODO put the rest)

```sh
git clone git@github.com:asdf2727/easy-sttts.git
./install.sh
```

If you ran uv sync before the install script, pywhispercpp will not be compiled with vulkan support. If you want to add it back (or change the gpu backend), run:

```sh
rm -rf packages/pywhispercpp/build && GGML_VULKAN=1 uv sync --reinstall-package pywhispercpp --no-cache
```

Or with another environment variable instead. You can see the options in the install script, they were copied from the pywhispercpp package README.

## Usage

1. Download your preferred whisper and piper models (whisper is also capable of downloading them on its own).
2. Place them in the `models/whispercpp` and `models/piper` directory.
3. Run `.venv/bin/activate && python src/easy_sttts/main.py`.

Enjoy!