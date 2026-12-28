import re

import numpy as np
from typing import Generator

from utils import DumpSignal

class BaseTTS:
    """Base class for all text-to-speech models."""
    def __call__(self, chunks: Generator[str | DumpSignal, None, None]) -> Generator[np.ndarray | DumpSignal, None, None]:
        raise NotImplementedError

class OfflineTTS(BaseTTS):
    """Base class for offline text-to-speech models."""
    def __init__(self, split: str = ".?!;\n"):
        self._buf = ""
        self._pattern = rf"([{split}]+)"

    def __call__(self, chunks: Generator[str | DumpSignal, None, None]) -> Generator[np.ndarray | DumpSignal, None, None]:
        for chunk in chunks:
            if isinstance(chunk, DumpSignal):
                yield from self._synthesize(self._buf)
                self._buf = ""
            else:
                self._buf += chunk
                splits = re.split(self._pattern, self._buf)
                self._buf = splits[-1] if len(splits) % 2 == 1 else ""
                for words, delims in zip(splits[0::2], splits[1::2]):
                    yield from self._synthesize(words + delims)

    def _synthesize(self, sentence: str) -> Generator[np.ndarray | DumpSignal, None, None]:
        raise NotImplementedError
