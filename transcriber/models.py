from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
from datetime import datetime


class TaskStatus(str, Enum):
    PENDING = "pending"
    UPLOADING = "uploading"
    PROCESSING = "processing"
    TRANSCRIBING = "transcribing"
    TRANSLATING = "translating"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Segment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    translation: Optional[str] = None


class TranscriptionResult(BaseModel):
    language: str
    segments: List[Segment]
    full_text: str
    model_used: str
    duration: float


class TranslationRequest(BaseModel):
    session_id: str
    target_language: str
    engine: str = "transformers"
    custom_prompt: Optional[str] = None


class ExportRequest(BaseModel):
    session_id: str
    format: str = "srt"  # srt or docx
    use_translation: bool = False
    target_lang: Optional[str] = None  # language code for translation
    title: Optional[str] = None
    series: Optional[str] = None
    episode: Optional[str] = None
    translator: Optional[str] = None
    editor: Optional[str] = None
    max_line_chars: int = 42
    convert_diacritics: bool = False


class SegmentationParams(BaseModel):
    min_duration: float = Field(default=1.0, ge=0.5, le=3.0)
    max_duration: float = Field(default=5.0, ge=3.0, le=10.0)
    max_chars: int = Field(default=80, ge=40, le=120)
    use_vad: bool = True
    combine_short: bool = True
    split_long: bool = True


class TranscriptionRequest(BaseModel):
    session_id: str
    model_size: str = "small"
    language: Optional[str] = None
    segmentation: SegmentationParams = SegmentationParams()
    extract_audio_only: bool = False


class TaskProgress(BaseModel):
    task_id: str
    session_id: str
    status: TaskStatus
    progress: float = 0.0
    message: str = ""
    result: Optional[TranscriptionResult] = None
    error: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class UploadSession(BaseModel):
    session_id: str
    filename: str
    total_size: int
    chunk_size: int
    total_chunks: int
    uploaded_chunks: List[int] = []
    file_path: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed: bool = False
