import re
import gc
import logging
import time
from typing import Optional, List, Callable, Dict, Any
from pathlib import Path

import torch
import whisper
import numpy as np

from config import (
    WHISPER_MODELS, DEFAULT_WHISPER_MODEL, DEVICE,
    HALLUCINATION_PATTERNS, SEGMENTATION_DEFAULTS
)
from models import Segment, TranscriptionResult, SegmentationParams

logger = logging.getLogger(__name__)

# Global model cache
_model_cache: Dict[str, Any] = {}


def get_device() -> str:
    if DEVICE == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        return "cpu"
    return DEVICE


def load_model(model_size: str = "small") -> Any:
    global _model_cache
    device = get_device()
    cache_key = f"{model_size}_{device}"
    
    if cache_key in _model_cache:
        logger.info(f"Using cached model: {model_size}")
        return _model_cache[cache_key]
    
    if model_size not in WHISPER_MODELS:
        raise ValueError(f"Invalid model size: {model_size}. Choose from: {WHISPER_MODELS}")
    
    logger.info(f"Loading Whisper model: {model_size} on {device}")
    start = time.time()
    
    try:
        model = whisper.load_model(model_size, device=device)
        elapsed = time.time() - start
        logger.info(f"Model loaded in {elapsed:.1f}s")
        _model_cache[cache_key] = model
        return model
    except Exception as e:
        logger.error(f"Failed to load model {model_size}: {e}")
        raise


def unload_model(model_size: str = None):
    global _model_cache
    if model_size:
        keys_to_remove = [k for k in _model_cache if k.startswith(model_size)]
        for key in keys_to_remove:
            del _model_cache[key]
    else:
        _model_cache.clear()
    
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_hallucination(text: str) -> bool:
    text = text.strip()
    if not text:
        return True
    for pattern in HALLUCINATION_PATTERNS:
        if re.match(pattern, text):
            return True
    return False


def filter_hallucinations(segments: List[Dict]) -> List[Dict]:
    filtered = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if not is_hallucination(text):
            filtered.append(seg)
    return filtered


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio using RMS"""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 0:
        target_rms = 0.1
        audio = audio * (target_rms / rms)
    return np.clip(audio, -1.0, 1.0)


def transcribe_audio(
    audio_path: str,
    model_size: str = "small",
    language: Optional[str] = None,
    segmentation: SegmentationParams = SegmentationParams(),
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> TranscriptionResult:
    device = get_device()
    
    if progress_callback:
        progress_callback(0.05, f"Loading model {model_size}...")
    
    if cancel_check and cancel_check():
        raise CancelledError("Transcription cancelled")
    
    model = load_model(model_size)
    
    if progress_callback:
        progress_callback(0.15, "Loading audio...")
    
    audio = whisper.load_audio(str(audio_path))
    audio = normalize_audio(audio)
    
    if progress_callback:
        progress_callback(0.2, "Transcribing...")
    
    transcribe_opts = {
        "verbose": False,
        "fp16": device == "cuda",
    }
    if language:
        transcribe_opts["language"] = language
    
    if cancel_check and cancel_check():
        raise CancelledError("Transcription cancelled")
    
    result = model.transcribe(str(audio_path), **transcribe_opts)
    
    if progress_callback:
        progress_callback(0.7, "Processing segments...")
    
    raw_segments = result.get("segments", [])
    detected_language = result.get("language", "unknown")
    
    raw_segments = filter_hallucinations(raw_segments)
    
    segments = post_process_segments(raw_segments, segmentation)
    
    if progress_callback:
        progress_callback(0.9, "Finalizing...")
    
    full_text = " ".join(seg.text for seg in segments)
    
    # Calculate total duration
    duration = segments[-1].end if segments else 0.0
    
    return TranscriptionResult(
        language=detected_language,
        segments=segments,
        full_text=full_text,
        model_used=model_size,
        duration=duration,
    )


def post_process_segments(
    raw_segments: List[Dict],
    params: SegmentationParams
) -> List[Segment]:
    """Apply segmentation rules to raw Whisper segments."""
    segments = []
    
    for i, seg in enumerate(raw_segments):
        text = seg.get("text", "").strip()
        if not text:
            continue
        
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        duration = end - start
        
        # Split long segments
        if params.split_long and duration > params.max_duration:
            sub_segments = split_segment(start, end, text, params.max_chars)
            segments.extend(sub_segments)
        # Combine short segments
        elif params.combine_short and duration < params.min_duration and segments:
            prev = segments[-1]
            combined_text = prev.text + " " + text
            if len(combined_text) <= params.max_chars:
                segments[-1] = Segment(
                    id=prev.id,
                    start=prev.start,
                    end=end,
                    text=combined_text.strip(),
                )
                continue
        
        segments.append(Segment(
            id=len(segments),
            start=round(start, 3),
            end=round(end, 3),
            text=text,
        ))
    
    # Re-index
    for i, seg in enumerate(segments):
        segments[i] = Segment(
            id=i,
            start=seg.start,
            end=seg.end,
            text=seg.text,
            translation=seg.translation,
        )
    
    return segments


def split_segment(start: float, end: float, text: str, max_chars: int) -> List[Segment]:
    """Split a long segment into smaller ones based on max_chars."""
    words = text.split()
    sub_segments = []
    current_text = []
    current_len = 0
    total_duration = end - start
    total_chars = len(text)
    
    time_per_char = total_duration / max(total_chars, 1)
    current_start = start
    
    for word in words:
        if current_len + len(word) + 1 > max_chars and current_text:
            seg_text = " ".join(current_text)
            seg_end = current_start + len(seg_text) * time_per_char
            sub_segments.append(Segment(
                id=len(sub_segments),
                start=round(current_start, 3),
                end=round(seg_end, 3),
                text=seg_text,
            ))
            current_start = seg_end
            current_text = []
            current_len = 0
        
        current_text.append(word)
        current_len += len(word) + 1
    
    if current_text:
        seg_text = " ".join(current_text)
        sub_segments.append(Segment(
            id=len(sub_segments),
            start=round(current_start, 3),
            end=round(end, 3),
            text=seg_text,
        ))
    
    return sub_segments


def get_model_status() -> Dict[str, Any]:
    """Return status of loaded models."""
    device = get_device()
    loaded = {}
    for key, model in _model_cache.items():
        loaded[key] = {
            "loaded": True,
            "device": device,
        }
    return {
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "loaded_models": loaded,
        "available_models": WHISPER_MODELS,
    }


class CancelledError(Exception):
    pass
