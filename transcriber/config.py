import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
TEMP_DIR = BASE_DIR / "temp"

UPLOAD_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 10 * 1024 * 1024  # 10MB
MAX_FILE_SIZE = 50 * 1024 * 1024 * 1024  # 50GB
SESSION_LIFETIME_HOURS = 24
PROCESSING_TIMEOUT = 7200  # 2 hours

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mxf"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
ALLOWED_EXTENSIONS = ALLOWED_VIDEO_EXTENSIONS | ALLOWED_AUDIO_EXTENSIONS

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "large-v3"]
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_LANGUAGE = None  # auto-detect

SEGMENTATION_DEFAULTS = {
    "min_duration": 1.0,
    "max_duration": 5.0,
    "max_chars": 80,
}

HALLUCINATION_PATTERNS = [
    r"(?i)thank(?:s| you) for watching\.?$",
    r"(?i)subscribe to (?:my|our|the) channel",
    r"(?i)like and subscribe",
    r"(?i)don't forget to subscribe",
    r"(?i)please subscribe",
    r"(?i)^♪.*♪$",
    r"(?i)^\[music\]$",
    r"(?i)^\[applause\]$",
    r"(?i)^you\.$",
    r"(?i)^the\.$",
    r"(?i)^bye\.?$",
    r"(?i)^thanks for watching",
    r"(?i)video\s*by\s*",
    r"(?i)^\s*$",
]

TRANSLATION_ENGINES = ["transformers", "vllm", "llm"]

LANGUAGES = {
    "en": "English", "ro": "Romanian", "fr": "French", "de": "German",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "nl": "Dutch",
    "ru": "Russian", "uk": "Ukrainian", "pl": "Polish", "cs": "Czech",
    "sk": "Slovak", "hu": "Hungarian", "bg": "Bulgarian", "hr": "Croatian",
    "sr": "Serbian", "sl": "Slovenian", "el": "Greek", "tr": "Turkish",
    "ar": "Arabic", "he": "Hebrew", "fa": "Persian", "hi": "Hindi",
    "bn": "Bengali", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian",
    "ms": "Malay", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "no": "Norwegian",
    "et": "Estonian", "lv": "Latvian", "lt": "Lithuanian",
}

# Languages that need bridge translation (source -> en -> target)
BRIDGE_LANGUAGES = {"ko", "ja", "th", "bn", "hi", "fa", "he", "ar", "zh"}

DEVICE = "cuda" if os.environ.get("FORCE_CPU") != "1" else "cpu"
