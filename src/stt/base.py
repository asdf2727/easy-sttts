import numpy as np
from typing import Generator

from utils import DumpSignal

class BaseSTT:
    """Base class for offline speech-to-text models."""
    def __call__(self, chunks: Generator[np.ndarray | DumpSignal, None, None]) -> Generator[str | DumpSignal, None, None]:
        raise NotImplementedError

class OfflineSTT(BaseSTT):
    """Base class for offline speech-to-text models."""
    def __init__(self):
        self._buf = np.ndarray((0))

    def __call__(self, chunks: Generator[np.ndarray | DumpSignal, None, None]) -> Generator[str | DumpSignal, None, None]:
        for chunk in chunks:
            if isinstance(chunk, DumpSignal):
                yield from self._transcribe(self._buf)
                self._buf = np.ndarray((0))
                yield chunk
            else:
                self._buf = np.concatenate([self._buf, chunk])

    def _transcribe(self, buf: np.ndarray) -> Generator[str | DumpSignal, None, None]:
        raise NotImplementedError
