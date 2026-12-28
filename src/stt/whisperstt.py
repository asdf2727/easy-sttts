from typing import Generator

import numpy as np
from pywhispercpp.model import Model

from .base import OfflineSTT
from utils import WHISPER_MODELS_PATH, DumpSignal


class WhisperSTT(OfflineSTT):
    def __init__(self, model: str):
        super().__init__()
        self.model = Model(
            model,
            WHISPER_MODELS_PATH,
            #token_timestamps=True,
            #max_len=1,
            #split_on_word=True,
            redirect_whispercpp_logs_to=None,
            print_progress=False,
            #no_context=False,
        )

    def _transcribe(self, buf: np.ndarray) -> Generator[str | DumpSignal, None, None]:
        """Transcribe audio to text."""
        #print(f"Transcribing {buf.shape}")
        audio = np.ascontiguousarray(buf, dtype=np.float32)
        segments = self.model.transcribe(audio, extract_probability=False)
        for s in segments:
            yield s.text

# TODO
class StreamingWhisperSTT(WhisperSTT):
    pass