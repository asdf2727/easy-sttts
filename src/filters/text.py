import re
from typing import Generator

from utils import DumpSignal

class TextFilter:
    """Base class for filters applied on text streams."""
    def __call__(self, chunks: Generator[str | DumpSignal, None, None]) -> Generator[str | DumpSignal, None, None]:
        raise NotImplementedError


class TokenFilter(TextFilter):
    def __call__(self, chunks: Generator[str | DumpSignal, None, None]) -> Generator[str | DumpSignal, None, None]:
        for text in chunks:
            if isinstance(text, DumpSignal):
                yield text
                continue
            words = re.sub(r"\[.*?\]|\(.*?\)|\*.*?\*", "", text).strip()
            if not words:
                continue
            print(words)
            yield words
