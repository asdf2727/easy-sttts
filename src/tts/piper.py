from typing import Generator
from piper_tts import PiperVoice

import numpy as np

from utils import DumpSignal, PIPER_MODELS_PATH
from .base import OfflineTTS

class PiperTTS(OfflineTTS):
    def __init__(self, voice_path: str, split: str = ".?!;\n", chunk_size: int = 512):
        super().__init__(split)
        self.voice = PiperVoice.load(PIPER_MODELS_PATH / voice_path)
        self.chunk_size = chunk_size

    def get_sr(self):
        return self.voice.config.sample_rate

    def _synthesize(self, sentence: str) -> Generator[np.ndarray | DumpSignal, None, None]:
        if not any(c.isalpha() for c in sentence): return
        buf = np.zeros(0)
        size = self.chunk_size
        for chunk in self.voice.synthesize(sentence):
            buf = np.concatenate([buf, chunk.audio_float_array])
            while len(buf) >= size:
                yield buf[:size]
                buf = buf[size:]
        if len(buf):
            yield np.pad(buf, (0, size - len(buf)))  # zero-pad the tail
