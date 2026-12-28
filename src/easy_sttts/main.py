from filters import *
from src.io import *
from stt import *
from tts import *


def main():
    pipeline = [
        VADFilter(),
        WhisperSTT("large-v3-turbo"),
        TokenFilter(),
        PiperTTS("en_US-mei-high.onnx")
    ]
    result = DeviceSource(512, 16000).chunks()
    for stage in pipeline:
        result = stage(result)
    piper: PiperTTS = pipeline[-1]
    sink = DeviceSink(piper.chunk_size, piper.get_sr())
    print("Listening...")
    sink.dump_chunks(result)
    print("Done.")

if __name__ == '__main__':
    main()
