import os
from pathlib import Path

ROOT_PATH = Path(os.path.abspath(__file__)).parent.parent.parent
MODELS_PATH = ROOT_PATH / "models"
os.makedirs(MODELS_PATH, exist_ok=True)
WHISPER_MODELS_PATH = MODELS_PATH / "whispercpp"
os.makedirs(WHISPER_MODELS_PATH, exist_ok=True)
PIPER_MODELS_PATH = MODELS_PATH / "piper"
os.makedirs(PIPER_MODELS_PATH, exist_ok=True)
