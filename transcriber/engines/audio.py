import subprocess
import logging
import os
import json
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def check_ffmpeg() -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def get_media_info(file_path: str) -> dict:
    """Get media file info using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format", "-show_streams",
                str(file_path)
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
    except Exception as e:
        logger.error(f"ffprobe failed: {e}")
    return {}


def get_duration(file_path: str) -> float:
    """Get duration in seconds."""
    info = get_media_info(file_path)
    try:
        return float(info.get("format", {}).get("duration", 0))
    except (ValueError, TypeError):
        return 0.0


def is_video_file(file_path: str) -> bool:
    """Check if file is a video."""
    ext = Path(file_path).suffix.lower()
    from config import ALLOWED_VIDEO_EXTENSIONS
    return ext in ALLOWED_VIDEO_EXTENSIONS


def is_audio_file(file_path: str) -> bool:
    """Check if file is audio only."""
    ext = Path(file_path).suffix.lower()
    from config import ALLOWED_AUDIO_EXTENSIONS
    return ext in ALLOWED_AUDIO_EXTENSIONS


def extract_audio(
    input_path: str,
    output_path: str,
    sample_rate: int = 16000,
    progress_callback=None,
) -> str:
    """Extract audio from video file, convert to WAV 16kHz mono."""
    logger.info(f"Extracting audio: {input_path} -> {output_path}")
    
    duration = get_duration(input_path)
    
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-f", "wav",
        str(output_path),
    ]
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _, stderr = process.communicate(timeout=7200)
        
        if process.returncode != 0:
            error_msg = stderr.decode("utf-8", errors="replace")
            logger.error(f"ffmpeg extraction failed: {error_msg}")
            raise RuntimeError(f"Audio extraction failed: {error_msg}")
        
        if progress_callback:
            progress_callback(1.0, "Audio extracted")
        
        return output_path
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError("Audio extraction timed out")


def extract_frame(
    input_path: str,
    output_path: str,
    timestamp: float = 1.0,
) -> Optional[str]:
    """Extract a single frame from video for preview."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(timestamp),
        "-i", str(input_path),
        "-vframes", "1",
        "-q:v", "2",
        str(output_path),
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and os.path.exists(output_path):
            return output_path
    except Exception as e:
        logger.error(f"Frame extraction failed: {e}")
    
    return None


def convert_to_mp4(
    input_path: str,
    output_path: str,
    progress_callback=None,
) -> str:
    """Convert video to MP4 format."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(output_path),
    ]
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        _, stderr = process.communicate(timeout=7200)
        
        if process.returncode != 0:
            raise RuntimeError(f"Conversion failed: {stderr.decode()}")
        
        return output_path
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError("Conversion timed out")


def generate_waveform_data(audio_path: str, num_samples: int = 200) -> list:
    """Generate waveform data for visualization."""
    try:
        import numpy as np
        
        cmd = [
            "ffmpeg", "-y",
            "-i", str(audio_path),
            "-f", "s16le",
            "-ac", "1",
            "-ar", "8000",
            "pipe:1",
        ]
        
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        
        if result.returncode != 0:
            return []
        
        audio_data = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
        
        if len(audio_data) == 0:
            return []
        
        # Normalize
        audio_data = audio_data / np.max(np.abs(audio_data))
        
        # Downsample to num_samples
        chunk_size = len(audio_data) // num_samples
        if chunk_size < 1:
            return list(audio_data)
        
        waveform = []
        for i in range(num_samples):
            chunk = audio_data[i * chunk_size:(i + 1) * chunk_size]
            waveform.append(float(np.max(np.abs(chunk))))
        
        return waveform
    except Exception as e:
        logger.error(f"Waveform generation failed: {e}")
        return []
