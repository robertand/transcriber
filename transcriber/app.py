import os
import sys
import uuid
import time
import shutil
import logging
import asyncio
import hashlib
import threading
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional
from contextlib import asynccontextmanager

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config import (
    CHUNK_SIZE, MAX_FILE_SIZE, SESSION_LIFETIME_HOURS,
    ALLOWED_EXTENSIONS, WHISPER_MODELS, DEFAULT_WHISPER_MODEL,
    TRANSLATION_ENGINES, LANGUAGES, UPLOAD_DIR, TEMP_DIR,
    PROCESSING_TIMEOUT, SEGMENTATION_DEFAULTS,
)
from models import (
    TaskStatus, Segment, TranscriptionResult, TranslationRequest,
    ExportRequest, SegmentationParams, TranscriptionRequest,
    TaskProgress, UploadSession,
)
from engines.whisper_engine import transcribe_audio, get_model_status, unload_model, CancelledError
from engines.translation import translation_manager
from engines.audio import (
    extract_audio, extract_frame, get_media_info, get_duration,
    is_video_file, is_audio_file, check_ffmpeg,
)
from engines.export import generate_srt, generate_docx, convert_diacritics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ─── In-memory stores ───────────────────────────────────────────────
upload_sessions: Dict[str, UploadSession] = {}
task_progress: Dict[str, TaskProgress] = {}
session_data: Dict[str, dict] = {}  # session_id -> {segments, result, ...}

# Locks for thread safety
_upload_lock = threading.Lock()
_task_lock = threading.Lock()


# ─── Cleanup thread ──────────────────────────────────────────────────
def cleanup_old_sessions():
    """Remove sessions older than SESSION_LIFETIME_HOURS."""
    while True:
        try:
            now = datetime.utcnow()
            cutoff = now - timedelta(hours=SESSION_LIFETIME_HOURS)
            
            with _upload_lock:
                expired = [
                    sid for sid, sess in upload_sessions.items()
                    if sess.created_at < cutoff
                ]
                for sid in expired:
                    sess = upload_sessions.pop(sid, None)
                    if sess and sess.file_path:
                        try:
                            Path(sess.file_path).unlink(missing_ok=True)
                        except Exception:
                            pass
                    # Also cleanup temp dir for this session
                    session_temp = TEMP_DIR / sid
                    if session_temp.exists():
                        shutil.rmtree(session_temp, ignore_errors=True)
            
            with _task_lock:
                expired_tasks = [
                    tid for tid, tp in task_progress.items()
                    if tp.updated_at < cutoff
                ]
                for tid in expired_tasks:
                    task_progress.pop(tid, None)
            
            # Cleanup session data
            expired_sessions = [
                sid for sid in session_data
                if sid not in upload_sessions
            ]
            for sid in expired_sessions:
                session_data.pop(sid, None)
            
            if expired or expired_tasks:
                logger.info(f"Cleaned up {len(expired)} uploads, {len(expired_tasks)} tasks")
        except Exception as e:
            logger.error(f"Cleanup error: {e}")
        
        time.sleep(3600)  # Check every hour


cleanup_thread = threading.Thread(target=cleanup_old_sessions, daemon=True)
cleanup_thread.start()


# ─── App lifecycle ───────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Transcriber application...")
    check_ffmpeg() or logger.warning("ffmpeg not found! Audio extraction will fail.")
    UPLOAD_DIR.mkdir(exist_ok=True)
    TEMP_DIR.mkdir(exist_ok=True)
    yield
    logger.info("Shutting down...")


app = FastAPI(title="Transcriber", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ─── HTML page ───────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = static_dir / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ─── Config endpoints ────────────────────────────────────────────────
@app.get("/api/config")
async def get_config():
    return {
        "whisper_models": WHISPER_MODELS,
        "default_model": DEFAULT_WHISPER_MODEL,
        "languages": LANGUAGES,
        "translation_engines": TRANSLATION_ENGINES,
        "segmentation_defaults": SEGMENTATION_DEFAULTS,
        "max_file_size": MAX_FILE_SIZE,
        "chunk_size": CHUNK_SIZE,
    }


@app.get("/api/model-status")
async def model_status():
    return get_model_status()


# ─── Chunked upload endpoints ────────────────────────────────────────
@app.post("/api/upload/init")
async def init_upload(
    filename: str = Form(...),
    total_size: int = Form(...),
    file_hash: Optional[str] = Form(None),
):
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")
    
    if total_size > MAX_FILE_SIZE:
        raise HTTPException(400, f"File too large. Max: {MAX_FILE_SIZE // (1024**3)}GB")
    
    session_id = str(uuid.uuid4())
    chunk_size = CHUNK_SIZE
    total_chunks = (total_size + chunk_size - 1) // chunk_size
    
    session_temp = TEMP_DIR / session_id
    session_temp.mkdir(exist_ok=True)
    
    upload_sess = UploadSession(
        session_id=session_id,
        filename=filename,
        total_size=total_size,
        chunk_size=chunk_size,
        total_chunks=total_chunks,
        file_path=None,
    )
    
    with _upload_lock:
        upload_sessions[session_id] = upload_sess
    
    # Initialize session data
    session_data[session_id] = {
        "filename": filename,
        "total_size": total_size,
        "segments": None,
        "result": None,
        "translations": {},
    }
    
    logger.info(f"Upload initiated: {filename} ({total_size} bytes, {total_chunks} chunks)")
    
    return {
        "session_id": session_id,
        "chunk_size": chunk_size,
        "total_chunks": total_chunks,
    }


@app.post("/api/upload/chunk")
async def upload_chunk(
    session_id: str = Form(...),
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
):
    with _upload_lock:
        sess = upload_sessions.get(session_id)
    if not sess:
        raise HTTPException(404, "Upload session not found")
    
    if chunk_index in sess.uploaded_chunks:
        return {"status": "already_uploaded", "chunk_index": chunk_index}
    
    chunk_path = TEMP_DIR / session_id / f"chunk_{chunk_index:06d}"
    
    try:
        content = await chunk.read()
        with open(chunk_path, "wb") as f:
            f.write(content)
        
        with _upload_lock:
            sess.uploaded_chunks.append(chunk_index)
        
        return {
            "status": "ok",
            "chunk_index": chunk_index,
            "uploaded": len(sess.uploaded_chunks),
            "total": sess.total_chunks,
        }
    except Exception as e:
        logger.error(f"Chunk upload failed: {e}")
        raise HTTPException(500, f"Chunk upload failed: {e}")


@app.post("/api/upload/complete")
async def complete_upload(session_id: str = Form(...)):
    with _upload_lock:
        sess = upload_sessions.get(session_id)
    if not sess:
        raise HTTPException(404, "Upload session not found")
    
    if len(sess.uploaded_chunks) != sess.total_chunks:
        missing = sess.total_chunks - len(sess.uploaded_chunks)
        raise HTTPException(400, f"Missing {missing} chunks")
    
    # Assemble file
    ext = Path(sess.filename).suffix.lower()
    final_path = UPLOAD_DIR / f"{session_id}{ext}"
    
    try:
        with open(final_path, "wb") as outfile:
            for i in range(sess.total_chunks):
                chunk_path = TEMP_DIR / session_id / f"chunk_{i:06d}"
                if not chunk_path.exists():
                    raise FileNotFoundError(f"Missing chunk file: {i}")
                with open(chunk_path, "rb") as chunk_file:
                    shutil.copyfileobj(chunk_file, outfile)
        
        with _upload_lock:
            sess.file_path = str(final_path)
            sess.completed = True
        
        # Cleanup chunks
        shutil.rmtree(TEMP_DIR / session_id, ignore_errors=True)
        
        # Get file info
        duration = get_duration(str(final_path))
        media_info = get_media_info(str(final_path))
        is_video = is_video_file(str(final_path))
        
        # Generate preview frame for video
        preview_path = None
        if is_video:
            preview_path = str(UPLOAD_DIR / f"{session_id}_preview.jpg")
            extract_frame(str(final_path), preview_path, timestamp=min(1.0, duration / 2))
            if not Path(preview_path).exists():
                preview_path = None
        
        session_data[session_id]["file_path"] = str(final_path)
        session_data[session_id]["duration"] = duration
        session_data[session_id]["is_video"] = is_video
        session_data[session_id]["preview_path"] = preview_path
        
        logger.info(f"Upload complete: {sess.filename} -> {final_path}")
        
        return {
            "status": "complete",
            "session_id": session_id,
            "file_path": str(final_path),
            "filename": sess.filename,
            "duration": duration,
            "is_video": is_video,
            "preview_url": f"/api/preview/{session_id}" if preview_path else None,
            "media_url": f"/api/media/{session_id}",
        }
    except Exception as e:
        logger.error(f"Assembly failed: {e}")
        raise HTTPException(500, f"File assembly failed: {e}")


@app.get("/api/upload/status/{session_id}")
async def upload_status(session_id: str):
    with _upload_lock:
        sess = upload_sessions.get(session_id)
    if not sess:
        raise HTTPException(404, "Upload session not found")
    
    return {
        "session_id": session_id,
        "filename": sess.filename,
        "total_size": sess.total_size,
        "total_chunks": sess.total_chunks,
        "uploaded_chunks": len(sess.uploaded_chunks),
        "completed": sess.completed,
        "progress": len(sess.uploaded_chunks) / sess.total_chunks,
    }


# ─── Media serving ───────────────────────────────────────────────────
@app.get("/api/media/{session_id}")
async def serve_media(session_id: str, request: Request):
    with _upload_lock:
        sess = upload_sessions.get(session_id)
    if not sess or not sess.file_path:
        raise HTTPException(404, "File not found")
    
    file_path = Path(sess.file_path)
    if not file_path.exists():
        raise HTTPException(404, "File not found on disk")
    
    # For range requests (video seeking)
    file_size = file_path.stat().st_size
    content_type = "video/mp4" if is_video_file(str(file_path)) else "audio/mpeg"
    
    range_header = request.headers.get("range")
    if range_header:
        # Parse range
        range_str = range_header.replace("bytes=", "")
        start, end = range_str.split("-")
        start = int(start)
        end = int(end) if end else min(start + 1024 * 1024, file_size - 1)
        
        def iter_file():
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk_size = min(8192, remaining)
                    data = f.read(chunk_size)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data
        
        return StreamingResponse(
            iter_file(),
            status_code=206,
            media_type=content_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(end - start + 1),
            },
        )
    
    return FileResponse(file_path, media_type=content_type)


@app.get("/api/preview/{session_id}")
async def serve_preview(session_id: str):
    data = session_data.get(session_id, {})
    preview_path = data.get("preview_path")
    if not preview_path or not Path(preview_path).exists():
        raise HTTPException(404, "Preview not found")
    return FileResponse(preview_path, media_type="image/jpeg")


# ─── Transcription endpoints ─────────────────────────────────────────
@app.post("/api/transcribe")
async def start_transcription(
    request: TranscriptionRequest,
    background_tasks: BackgroundTasks,
):
    session_id = request.session_id
    
    with _upload_lock:
        sess = upload_sessions.get(session_id)
    if not sess or not sess.completed:
        raise HTTPException(400, "Upload session not found or not completed")
    
    file_path = sess.file_path
    if not Path(file_path).exists():
        raise HTTPException(400, "Uploaded file not found")
    
    task_id = str(uuid.uuid4())
    
    tp = TaskProgress(
        task_id=task_id,
        session_id=session_id,
        status=TaskStatus.PENDING,
        message="Queued for processing",
    )
    
    with _task_lock:
        task_progress[task_id] = tp
    
    # Launch background task
    background_tasks.add_task(
        run_transcription,
        task_id=task_id,
        session_id=session_id,
        file_path=file_path,
        model_size=request.model_size,
        language=request.language,
        segmentation=request.segmentation,
        extract_audio_only=request.extract_audio_only,
    )
    
    return {"task_id": task_id, "status": "pending"}


def run_transcription(
    task_id: str,
    session_id: str,
    file_path: str,
    model_size: str,
    language: Optional[str],
    segmentation: SegmentationParams,
    extract_audio_only: bool,
):
    """Background transcription task."""
    def update_progress(progress: float, message: str):
        with _task_lock:
            if task_id in task_progress:
                task_progress[task_id].progress = progress
                task_progress[task_id].message = message
                task_progress[task_id].updated_at = datetime.utcnow()
    
    def check_cancel() -> bool:
        with _task_lock:
            tp = task_progress.get(task_id)
            if tp and tp.status == TaskStatus.CANCELLED:
                return True
        return False
    
    try:
        with _task_lock:
            task_progress[task_id].status = TaskStatus.PROCESSING
            task_progress[task_id].updated_at = datetime.utcnow()
        
        # Extract audio if video
        audio_path = file_path
        if is_video_file(file_path):
            update_progress(0.02, "Extracting audio from video...")
            audio_path = str(TEMP_DIR / f"{session_id}_audio.wav")
            extract_audio(file_path, audio_path)
        
        if extract_audio_only:
            with _task_lock:
                task_progress[task_id].status = TaskStatus.COMPLETED
                task_progress[task_id].progress = 1.0
                task_progress[task_id].message = "Audio extracted"
                task_progress[task_id].updated_at = datetime.utcnow()
            session_data[session_id]["audio_path"] = audio_path
            return
        
        with _task_lock:
            task_progress[task_id].status = TaskStatus.TRANSCRIBING
            task_progress[task_id].updated_at = datetime.utcnow()
        
        # Transcribe
        result = transcribe_audio(
            audio_path=audio_path,
            model_size=model_size,
            language=language,
            segmentation=segmentation,
            progress_callback=update_progress,
            cancel_check=check_cancel,
        )
        
        # Store results
        session_data[session_id]["segments"] = result.segments
        session_data[session_id]["result"] = result
        session_data[session_id]["audio_path"] = audio_path
        
        with _task_lock:
            task_progress[task_id].status = TaskStatus.COMPLETED
            task_progress[task_id].progress = 1.0
            task_progress[task_id].message = "Transcription complete"
            task_progress[task_id].result = result
            task_progress[task_id].updated_at = datetime.utcnow()
        
        logger.info(f"Transcription complete: {task_id} ({len(result.segments)} segments)")
    
    except CancelledError:
        with _task_lock:
            task_progress[task_id].status = TaskStatus.CANCELLED
            task_progress[task_id].message = "Cancelled by user"
            task_progress[task_id].updated_at = datetime.utcnow()
    except Exception as e:
        logger.error(f"Transcription failed: {e}", exc_info=True)
        with _task_lock:
            task_progress[task_id].status = TaskStatus.FAILED
            task_progress[task_id].error = str(e)
            task_progress[task_id].message = f"Failed: {e}"
            task_progress[task_id].updated_at = datetime.utcnow()


@app.get("/api/task/{task_id}")
async def get_task_status(task_id: str):
    with _task_lock:
        tp = task_progress.get(task_id)
    if not tp:
        raise HTTPException(404, "Task not found")
    
    result_data = None
    if tp.result:
        result_data = {
            "language": tp.result.language,
            "model_used": tp.result.model_used,
            "duration": tp.result.duration,
            "full_text": tp.result.full_text,
            "segments": [
                {
                    "id": seg.id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "translation": seg.translation,
                }
                for seg in tp.result.segments
            ],
        }
    
    return {
        "task_id": tp.task_id,
        "session_id": tp.session_id,
        "status": tp.status.value,
        "progress": tp.progress,
        "message": tp.message,
        "error": tp.error,
        "result": result_data,
    }


@app.post("/api/task/{task_id}/cancel")
async def cancel_task(task_id: str):
    with _task_lock:
        tp = task_progress.get(task_id)
    if not tp:
        raise HTTPException(404, "Task not found")
    
    if tp.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
        raise HTTPException(400, f"Task already {tp.status.value}")
    
    with _task_lock:
        tp.status = TaskStatus.CANCELLED
        tp.message = "Cancelling..."
        tp.updated_at = datetime.utcnow()
    
    return {"status": "cancelling"}


# ─── Segments/Results endpoints ──────────────────────────────────────
@app.get("/api/segments/{session_id}")
async def get_segments(session_id: str, use_translation: bool = False):
    data = session_data.get(session_id)
    if not data:
        raise HTTPException(404, "Session not found")
    
    segments = data.get("segments")
    if not segments:
        raise HTTPException(404, "No segments found. Run transcription first.")
    
    return {
        "session_id": session_id,
        "segments": [
            {
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "translation": seg.translation,
                "display_text": (seg.translation if use_translation and seg.translation else seg.text),
            }
            for seg in segments
        ],
    }


@app.put("/api/segments/{session_id}/{segment_id}")
async def update_segment(session_id: str, segment_id: int, text: str = Form(...)):
    data = session_data.get(session_id)
    if not data or not data.get("segments"):
        raise HTTPException(404, "Session or segments not found")
    
    segments = data["segments"]
    for i, seg in enumerate(segments):
        if seg.id == segment_id:
            segments[i] = Segment(
                id=seg.id,
                start=seg.start,
                end=seg.end,
                text=text,
                translation=seg.translation,
            )
            return {"status": "updated", "segment_id": segment_id}
    
    raise HTTPException(404, f"Segment {segment_id} not found")


# ─── Translation endpoints ───────────────────────────────────────────
@app.post("/api/translate")
async def translate_segments(
    request: TranslationRequest,
    background_tasks: BackgroundTasks,
):
    data = session_data.get(request.session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments to translate")
    
    result = data.get("result")
    if not result:
        raise HTTPException(400, "No transcription result found")
    
    source_lang = result.language
    target_lang = request.target_language
    engine_name = request.engine
    
    if target_lang not in LANGUAGES:
        raise HTTPException(400, f"Unsupported target language: {target_lang}")
    
    task_id = str(uuid.uuid4())
    tp = TaskProgress(
        task_id=task_id,
        session_id=request.session_id,
        status=TaskStatus.TRANSLATING,
        message="Starting translation...",
    )
    
    with _task_lock:
        task_progress[task_id] = tp
    
    background_tasks.add_task(
        run_translation,
        task_id=task_id,
        session_id=request.session_id,
        source_lang=source_lang,
        target_lang=target_lang,
        engine_name=engine_name,
        custom_prompt=request.custom_prompt,
    )
    
    return {"task_id": task_id, "status": "pending"}


def run_translation(
    task_id: str,
    session_id: str,
    source_lang: str,
    target_lang: str,
    engine_name: str,
    custom_prompt: str = None,
):
    def update_progress(progress: float, message: str):
        with _task_lock:
            if task_id in task_progress:
                task_progress[task_id].progress = progress
                task_progress[task_id].message = message
                task_progress[task_id].updated_at = datetime.utcnow()
    
    def check_cancel() -> bool:
        with _task_lock:
            tp = task_progress.get(task_id)
            return tp and tp.status == TaskStatus.CANCELLED
    
    try:
        data = session_data[session_id]
        segments = data["segments"]
        
        translated = translation_manager.translate_segments(
            segments=segments,
            source_lang=source_lang,
            target_lang=target_lang,
            engine_name=engine_name,
            custom_prompt=custom_prompt,
            progress_callback=update_progress,
            cancel_check=check_cancel,
        )
        
        # Store translations separately - don't modify original segments
        if "translations" not in data:
            data["translations"] = {}
        data["translations"][target_lang] = translated
        
        with _task_lock:
            task_progress[task_id].status = TaskStatus.COMPLETED
            task_progress[task_id].progress = 1.0
            task_progress[task_id].message = f"Translated to {LANGUAGES.get(target_lang, target_lang)}"
            task_progress[task_id].updated_at = datetime.utcnow()
        
    except CancelledError:
        with _task_lock:
            task_progress[task_id].status = TaskStatus.CANCELLED
            task_progress[task_id].message = "Translation cancelled"
            task_progress[task_id].updated_at = datetime.utcnow()
    except Exception as e:
        logger.error(f"Translation failed: {e}", exc_info=True)
        with _task_lock:
            task_progress[task_id].status = TaskStatus.FAILED
            task_progress[task_id].error = str(e)
            task_progress[task_id].message = f"Failed: {e}"
            task_progress[task_id].updated_at = datetime.utcnow()


# ─── Export endpoints ────────────────────────────────────────────────
@app.post("/api/export/srt")
async def export_srt(request: ExportRequest):
    data = session_data.get(request.session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments to export")
    
    # Get segments with translations from translations dict
    original_segments = data["segments"]
    segments = original_segments
    
    if request.use_translation:
        # Get translated segments from translations dict
        translated_segments = data.get("translations", {}).get(request.target_lang or "en")
        if translated_segments:
            # Create segments with translation field populated
            segments = []
            for orig, trans in zip(original_segments, translated_segments):
                seg = Segment(
                    id=orig.id,
                    start=orig.start,
                    end=orig.end,
                    text=orig.text,
                    translation=trans.translation,
                )
                segments.append(seg)
    
    srt_content = generate_srt(
        segments=segments,
        use_translation=request.use_translation,
        convert_diac=request.convert_diacritics,
        max_line_chars=request.max_line_chars,
    )
    
    filename = Path(data.get("filename", "subtitles")).stem
    if request.use_translation:
        filename += "_translated"
    filename += ".srt"
    
    return StreamingResponse(
        iter([srt_content.encode("utf-8")]),
        media_type="text/srt",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export/docx")
async def export_docx(request: ExportRequest):
    data = session_data.get(request.session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments to export")
    
    original_segments = data["segments"]
    segments = original_segments
    
    if request.use_translation and request.target_lang:
        translated_segments = data.get("translations", {}).get(request.target_lang)
        if translated_segments:
            segments = []
            for orig, trans in zip(original_segments, translated_segments):
                seg = Segment(
                    id=orig.id,
                    start=orig.start,
                    end=orig.end,
                    text=orig.text,
                    translation=trans.translation,
                )
                segments.append(seg)
    
    docx_bytes = generate_docx(
        segments=segments,
        use_translation=request.use_translation,
        convert_diac=request.convert_diacritics,
        max_line_chars=request.max_line_chars,
        title=request.title or data.get("filename", ""),
        series=request.series or "",
        episode=request.episode or "",
        translator=request.translator or "",
        editor=request.editor or "",
    )
    
    filename = Path(data.get("filename", "subtitles")).stem
    if request.use_translation:
        filename += "_translated"
    filename += ".docx"
    
    return StreamingResponse(
        iter([docx_bytes]),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export/srt/original")
async def export_srt_original(request: ExportRequest):
    """Export original subtitles only (no translation)."""
    data = session_data.get(request.session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments to export")
    
    segments = data["segments"]
    srt_content = generate_srt(
        segments=segments,
        use_translation=False,
        convert_diac=request.convert_diacritics,
        max_line_chars=request.max_line_chars,
    )
    
    filename = Path(data.get("filename", "subtitles")).stem + "_original.srt"
    
    return StreamingResponse(
        iter([srt_content.encode("utf-8")]),
        media_type="text/srt",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export/srt/translated")
async def export_srt_translated(request: ExportRequest):
    """Export translated subtitles only."""
    data = session_data.get(request.session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments to export")
    
    if not request.target_lang or request.target_lang not in data.get("translations", {}):
        raise HTTPException(400, f"No translation available for language: {request.target_lang}")
    
    original_segments = data["segments"]
    translated_segments = data["translations"][request.target_lang]
    
    segments = []
    for orig, trans in zip(original_segments, translated_segments):
        seg = Segment(
            id=orig.id,
            start=orig.start,
            end=orig.end,
            text=orig.text,
            translation=trans.translation,
        )
        segments.append(seg)
    
    srt_content = generate_srt(
        segments=segments,
        use_translation=True,
        convert_diac=request.convert_diacritics,
        max_line_chars=request.max_line_chars,
    )
    
    filename = Path(data.get("filename", "subtitles")).stem + f"_translated_{request.target_lang}.srt"
    
    return StreamingResponse(
        iter([srt_content.encode("utf-8")]),
        media_type="text/srt",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/export/text/{session_id}")
async def export_text(session_id: str, use_translation: bool = False):
    data = session_data.get(session_id)
    if not data or not data.get("segments"):
        raise HTTPException(400, "No segments")
    
    segments = data["segments"]
    if use_translation:
        text = "\n".join(seg.translation or seg.text for seg in segments)
    else:
        text = "\n".join(seg.text for seg in segments)
    
    return {"text": text}


# ─── Run ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=False,
        log_level="info",
    )
