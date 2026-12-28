from collections import deque
from typing import Generator

import numpy as np
import silero_vad
import torch

from utils import DumpSignal

class SoundFilter:
    """Base class for filters applied on audio streams."""
    def __call__(self, chunks: Generator[np.ndarray | DumpSignal, None, None]) -> Generator[np.ndarray | DumpSignal, None, None]:
        raise NotImplementedError


class VADFilter(SoundFilter):
    def __init__(self, start_p: float = 0.5, stop_p: float = 0.1, preroll: int = 10):
        super().__init__()
        self.vad = silero_vad.load_silero_vad(onnx=True)
        assert start_p > stop_p, "start_p must be greater than stop_p"
        assert 0 < start_p < 1, "start_p must be between 0 and 1"
        assert 0 < stop_p < 1, "stop_p must be between 0 and 1"
        self.start_p = start_p
        self.stop_p = stop_p
        self._preroll = preroll

    def __call__(self, chunks: Generator[np.ndarray | DumpSignal, None, None]) -> Generator[np.ndarray | DumpSignal, None, None]:
        preroll = deque(maxlen=self._preroll)
        speaking = False
        for in_chunk in chunks:
            if isinstance(in_chunk, DumpSignal):
                yield in_chunk
                continue
            speech_prob = self.vad(torch.from_numpy(in_chunk), 16000)
            if speaking:
                if speech_prob >= self.stop_p:
                    yield in_chunk
                    continue
                speaking = False
                #print("Speech stopped")
                yield DumpSignal(reason="VAD filter cutoff")
            else:
                if speech_prob < self.start_p:
                    preroll.append(in_chunk)
                    continue
                speaking = True
                for chunk in preroll:
                    yield chunk
                preroll.clear()
                #print("Speech detected")
