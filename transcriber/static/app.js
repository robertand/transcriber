/* ═══════════════════════════════════════════════════════════════════
   TRANSCRIBER - Frontend Application
   ═══════════════════════════════════════════════════════════════════ */

const API = '';
let CONFIG = {};
let currentSessionId = null;
let currentTaskId = null;
let currentSegments = [];
let selectedModel = 'small';
let selectedLanguage = '';
let uploadPaused = false;
let uploadCancelled = false;
let uploadXHR = null;
let pollingTimer = null;
let videoPollingTimer = null;

// ─── Initialization ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  try {
    const resp = await fetch(`${API}/api/config`);
    CONFIG = await resp.json();
    initUI();
  } catch (e) {
    toast('Failed to load configuration', 'error');
  }
});

function initUI() {
  // Model options
  const container = document.getElementById('modelOptions');
  const modelSizes = { tiny: '~1GB', base: '~1GB', small: '~2GB', medium: '~5GB', large: '~10GB', 'large-v3': '~10GB' };
  CONFIG.whisper_models.forEach(model => {
    const div = document.createElement('div');
    div.className = `model-option${model === CONFIG.default_model ? ' selected' : ''}`;
    div.dataset.model = model;
    div.innerHTML = `<div class="model-name">${model}</div><div class="model-size">${modelSizes[model] || ''}</div>`;
    div.onclick = () => selectModel(model);
    container.appendChild(div);
  });

  // Language selects
  const langSelect = document.getElementById('languageSelect');
  const targetLang = document.getElementById('targetLanguage');
  Object.entries(CONFIG.languages).forEach(([code, name]) => {
    const opt1 = new Option(name, code);
    const opt2 = new Option(name, code);
    langSelect.appendChild(opt1);
    targetLang.appendChild(opt2);
  });

  // Translation toggle
  document.getElementById('enableTranslation').onchange = function () {
    document.getElementById('translationOptions').classList.toggle('hidden', !this.checked);
  };

  // Upload zone
  const zone = document.getElementById('uploadZone');
  const input = document.getElementById('fileInput');
  
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0]);
  });
  input.addEventListener('change', e => { if (e.target.files.length) handleFileSelect(e.target.files[0]); });

  // Video player setup
  const video = document.getElementById('mainVideo');
  video.addEventListener('timeupdate', onVideoTimeUpdate);
  video.addEventListener('play', () => { document.getElementById('playPauseBtn').textContent = '⏸'; });
  video.addEventListener('pause', () => { document.getElementById('playPauseBtn').textContent = '▶'; });
  video.addEventListener('ended', () => { document.getElementById('playPauseBtn').textContent = '▶'; });
}

// ─── Model Selection ────────────────────────────────────────────
function selectModel(model) {
  selectedModel = model;
  document.querySelectorAll('.model-option').forEach(el => {
    el.classList.toggle('selected', el.dataset.model === model);
  });
}

// ─── File Upload ────────────────────────────────────────────────
async function handleFileSelect(file) {
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  const allowedExts = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.mxf', '.mp3', '.wav', '.m4a', '.flac', '.ogg'];
  
  if (!allowedExts.includes(ext)) {
    toast(`Unsupported file type: ${ext}`, 'error');
    return;
  }

  // Show file preview locally
  const preview = document.getElementById('filePreview');
  const videoEl = document.getElementById('previewVideo');
  const imgEl = document.getElementById('previewImage');
  
  document.getElementById('fileName').textContent = file.name;
  document.getElementById('fileSize').textContent = formatBytes(file.size);

  const isVideo = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.mxf'].includes(ext);
  
  if (isVideo) {
    const url = URL.createObjectURL(file);
    videoEl.src = url;
    videoEl.style.display = 'block';
    imgEl.style.display = 'none';
    videoEl.onloadedmetadata = () => {
      document.getElementById('fileDuration').textContent = formatDuration(videoEl.duration);
    };
  } else {
    videoEl.style.display = 'none';
    imgEl.style.display = 'none';
    document.getElementById('fileDuration').textContent = 'Audio file';
  }

  preview.classList.remove('hidden');
  
  // Start chunked upload
  await startChunkedUpload(file);
}

async function startChunkedUpload(file) {
  uploadPaused = false;
  uploadCancelled = false;

  const progressEl = document.getElementById('uploadProgress');
  progressEl.classList.remove('hidden');

  // Init upload session
  let initData;
  try {
    const formData = new FormData();
    formData.append('filename', file.name);
    formData.append('total_size', file.size.toString());
    
    const resp = await fetch(`${API}/api/upload/init`, { method: 'POST', body: formData });
    if (!resp.ok) throw new Error(await resp.text());
    initData = await resp.json();
  } catch (e) {
    toast('Failed to initialize upload: ' + e.message, 'error');
    return;
  }

  currentSessionId = initData.session_id;
  const { chunk_size, total_chunks } = initData;

  // Create chunk indicators
  const indicatorsEl = document.getElementById('chunkIndicators');
  indicatorsEl.innerHTML = '';
  for (let i = 0; i < total_chunks; i++) {
    const dot = document.createElement('div');
    dot.className = 'chunk-dot';
    dot.id = `chunk-${i}`;
    indicatorsEl.appendChild(dot);
  }

  document.getElementById('uploadChunks').textContent = `0/${total_chunks} chunks`;

  // Upload chunks
  let uploaded = 0;
  let startTime = Date.now();
  let lastBytes = 0;
  let lastTime = startTime;

  for (let i = 0; i < total_chunks; i++) {
    // Check pause/cancel
    while (uploadPaused) {
      await sleep(200);
      if (uploadCancelled) break;
    }
    if (uploadCancelled) break;

    const start = i * chunk_size;
    const end = Math.min(start + chunk_size, file.size);
    const chunk = file.slice(start, end);

    const formData = new FormData();
    formData.append('session_id', currentSessionId);
    formData.append('chunk_index', i.toString());
    formData.append('chunk', chunk, `chunk_${i}`);

    try {
      // Mark active chunk
      const dotEl = document.getElementById(`chunk-${i}`);
      if (dotEl) dotEl.classList.add('active');

      await uploadChunk(formData);

      // Mark uploaded
      if (dotEl) {
        dotEl.classList.remove('active');
        dotEl.classList.add('uploaded');
      }

      uploaded++;
      const pct = Math.round((uploaded / total_chunks) * 100);
      
      document.getElementById('uploadBar').style.width = pct + '%';
      document.getElementById('uploadPercent').textContent = pct + '%';
      document.getElementById('uploadChunks').textContent = `${uploaded}/${total_chunks} chunks`;

      // Speed calculation
      const now = Date.now();
      const timeDelta = (now - lastTime) / 1000;
      if (timeDelta > 0) {
        const bytesDelta = chunk.size;
        const speed = bytesDelta / timeDelta / (1024 * 1024);
        document.getElementById('uploadSpeed').textContent = speed.toFixed(1) + ' MB/s';
        
        const remainingBytes = (total_chunks - uploaded) * chunk_size;
        const eta = remainingBytes / (speed * 1024 * 1024);
        document.getElementById('uploadETA').textContent = formatDuration(eta) + ' remaining';
      }
      lastTime = now;

    } catch (e) {
      // Retry once
      try {
        await sleep(1000);
        await uploadChunk(formData);
        uploaded++;
      } catch (e2) {
        toast(`Chunk ${i} failed: ${e2.message}`, 'error');
        uploadCancelled = true;
      }
    }
  }

  if (uploadCancelled) {
    document.getElementById('uploadStatus').textContent = 'Upload cancelled';
    return;
  }

  // Complete upload
  document.getElementById('uploadStatus').textContent = 'Finalizing...';
  
  try {
    const formData = new FormData();
    formData.append('session_id', currentSessionId);
    
    const resp = await fetch(`${API}/api/upload/complete`, { method: 'POST', body: formData });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();

    document.getElementById('uploadStatus').textContent = 'Upload complete!';
    document.getElementById('uploadBar').style.width = '100%';
    document.getElementById('uploadPercent').textContent = '100%';

    // Show preview from server if video
    if (data.preview_url) {
      document.getElementById('previewImage').src = data.preview_url;
      document.getElementById('previewImage').style.display = 'block';
      document.getElementById('previewVideo').style.display = 'none';
    }

    // Setup video player source
    if (data.media_url) {
      const mainVideo = document.getElementById('mainVideo');
      mainVideo.querySelector('source').src = data.media_url;
      mainVideo.load();
    }

    // Show main grid
    document.getElementById('mainGrid').classList.remove('hidden');
    document.getElementById('startFab').disabled = false;
    
    toast('File uploaded successfully!', 'success');
    
  } catch (e) {
    toast('Failed to finalize upload: ' + e.message, 'error');
  }
}

async function uploadChunk(formData) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    uploadXHR = xhr;
    xhr.open('POST', `${API}/api/upload/chunk`);
    xhr.timeout = 120000;
    
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText));
      } else {
        reject(new Error(`HTTP ${xhr.status}: ${xhr.responseText}`));
      }
    };
    xhr.onerror = () => reject(new Error('Network error'));
    xhr.ontimeout = () => reject(new Error('Timeout'));
    xhr.send(formData);
  });
}

function togglePauseUpload() {
  uploadPaused = !uploadPaused;
  document.getElementById('pauseUploadBtn').textContent = uploadPaused ? '▶ Resume' : '⏸ Pause';
  document.getElementById('uploadStatus').textContent = uploadPaused ? 'Paused' : 'Uploading...';
}

function cancelUpload() {
  uploadCancelled = true;
  uploadPaused = false;
  if (uploadXHR) uploadXHR.abort();
  document.getElementById('uploadStatus').textContent = 'Cancelled';
}

// ─── Processing ─────────────────────────────────────────────────
async function startProcessing() {
  if (!currentSessionId) {
    toast('No file uploaded', 'error');
    return;
  }

  const fab = document.getElementById('startFab');
  fab.disabled = true;

  const taskCard = document.getElementById('taskProgressCard');
  taskCard.classList.remove('hidden');

  const body = {
    session_id: currentSessionId,
    model_size: selectedModel,
    language: document.getElementById('languageSelect').value || null,
    segmentation: {
      min_duration: parseFloat(document.getElementById('minDuration').value),
      max_duration: parseFloat(document.getElementById('maxDuration').value),
      max_chars: parseInt(document.getElementById('maxChars').value),
      use_vad: document.getElementById('useVAD').checked,
      combine_short: document.getElementById('combineShort').checked,
      split_long: document.getElementById('splitLong').checked,
    },
    extract_audio_only: document.getElementById('extractAudioOnly').checked,
  };

  try {
    const resp = await fetch(`${API}/api/transcribe`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();

    currentTaskId = data.task_id;
    startTaskPolling(data.task_id);
    
  } catch (e) {
    toast('Failed to start processing: ' + e.message, 'error');
    fab.disabled = false;
  }
}

function startTaskPolling(taskId) {
  if (pollingTimer) clearInterval(pollingTimer);
  
  pollingTimer = setInterval(async () => {
    try {
      const resp = await fetch(`${API}/api/task/${taskId}`);
      if (!resp.ok) throw new Error('Polling failed');
      const data = await resp.json();

      // Update UI
      const bar = document.getElementById('taskProgressBar');
      const msg = document.getElementById('taskProgressMsg');
      const badge = document.getElementById('taskStatusBadge');

      bar.style.width = (data.progress * 100) + '%';
      msg.textContent = data.message || 'Processing...';

      badge.className = `status-badge ${data.status}`;
      badge.textContent = data.status;

      if (data.status === 'completed') {
        clearInterval(pollingTimer);
        bar.classList.add('completed');
        toast('Transcription complete!', 'success');
        
        // Load segments
        await loadSegments();
        
        // Start translation if enabled
        if (document.getElementById('enableTranslation').checked) {
          await startTranslation();
        }
        
        document.getElementById('startFab').disabled = false;
      } else if (data.status === 'failed') {
        clearInterval(pollingTimer);
        bar.classList.add('error');
        toast('Processing failed: ' + (data.error || data.message), 'error');
        document.getElementById('startFab').disabled = false;
      } else if (data.status === 'cancelled') {
        clearInterval(pollingTimer);
        toast('Processing cancelled', 'warning');
        document.getElementById('startFab').disabled = false;
      }
    } catch (e) {
      // Silently retry
    }
  }, 1500);
}

async function cancelTask() {
  if (!currentTaskId) return;
  try {
    await fetch(`${API}/api/task/${currentTaskId}/cancel`, { method: 'POST' });
    toast('Cancellation requested', 'info');
  } catch (e) {
    toast('Failed to cancel', 'error');
  }
}

// ─── Translation ────────────────────────────────────────────────
async function startTranslation() {
  const targetLang = document.getElementById('targetLanguage').value;
  if (!targetLang) {
    toast('No target language selected', 'warning');
    return;
  }

  const engine = document.getElementById('translationEngine').value;
  const customPrompt = document.getElementById('customPrompt').value || null;

  try {
    const resp = await fetch(`${API}/api/translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSessionId,
        target_language: targetLang,
        engine: engine,
        custom_prompt: customPrompt,
      }),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();

    // Poll translation task
    const transTaskId = data.task_id;
    toast('Translation started...', 'info');

    const interval = setInterval(async () => {
      try {
        const r = await fetch(`${API}/api/task/${transTaskId}`);
        const td = await r.json();
        
        if (td.status === 'completed') {
          clearInterval(interval);
          toast('Translation complete!', 'success');
          await loadSegments(true);
        } else if (td.status === 'failed') {
          clearInterval(interval);
          toast('Translation failed: ' + (td.error || td.message), 'error');
        } else if (td.status === 'cancelled') {
          clearInterval(interval);
          toast('Translation cancelled', 'warning');
        }
      } catch (e) { /* retry */ }
    }, 1500);

  } catch (e) {
    toast('Translation failed: ' + e.message, 'error');
  }
}

// ─── Load Segments ──────────────────────────────────────────────
async function loadSegments(useTranslation = false) {
  try {
    const resp = await fetch(`${API}/api/segments/${currentSessionId}?use_translation=${useTranslation}`);
    if (!resp.ok) throw new Error('Failed to load segments');
    const data = await resp.json();

    currentSegments = data.segments;
    renderSegments(data.segments);
    renderFullText(data.segments, useTranslation);
  } catch (e) {
    toast('Failed to load segments: ' + e.message, 'error');
  }
}

function renderSegments(segments) {
  const container = document.getElementById('segmentsContainer');
  container.innerHTML = '';

  if (!segments.length) {
    container.innerHTML = '<div class="empty-state"><div class="empty-icon">📝</div><p>No segments found.</p></div>';
    return;
  }

  segments.forEach(seg => {
    const div = document.createElement('div');
    div.className = 'segment-item';
    div.id = `segment-${seg.id}`;
    div.innerHTML = `
      <span class="segment-id">#${seg.id + 1}</span>
      <span class="segment-time" onclick="seekToSegment(${seg.start})" title="Click to seek">${formatTimestamp(seg.start)}</span>
      <div class="segment-text">
        <div class="text-display" id="seg-text-${seg.id}">${escapeHtml(seg.text)}</div>
        ${seg.translation ? `<div class="segment-translation">${escapeHtml(seg.translation)}</div>` : ''}
        <div class="segment-actions">
          <button class="btn btn-sm btn-secondary" onclick="editSegment(${seg.id})">✏️</button>
        </div>
      </div>
    `;
    div.addEventListener('dblclick', () => editSegment(seg.id));
    container.appendChild(div);
  });
}

function renderFullText(segments, useTranslation = false) {
  const textarea = document.getElementById('fullTextArea');
  if (useTranslation) {
    textarea.value = segments.map(s => s.translation || s.text).join('\n');
  } else {
    textarea.value = segments.map(s => s.text).join('\n');
  }
}

// ─── Segment Editing ────────────────────────────────────────────
function editSegment(segId) {
  const seg = currentSegments.find(s => s.id === segId);
  if (!seg) return;

  const displayEl = document.getElementById(`seg-text-${segId}`);
  if (displayEl.tagName === 'TEXTAREA') return; // Already editing

  const textarea = document.createElement('textarea');
  textarea.value = seg.text;
  textarea.rows = 2;
  
  textarea.addEventListener('blur', async () => {
    const newText = textarea.value.trim();
    if (newText !== seg.text) {
      try {
        const formData = new FormData();
        formData.append('text', newText);
        const resp = await fetch(`${API}/api/segments/${currentSessionId}/${segId}`, {
          method: 'PUT',
          body: formData,
        });
        if (resp.ok) {
          seg.text = newText;
          toast('Segment updated', 'success');
        }
      } catch (e) {
        toast('Failed to save', 'error');
      }
    }
    
    const div = document.createElement('div');
    div.className = 'text-display';
    div.id = `seg-text-${segId}`;
    div.textContent = seg.text;
    textarea.parentNode.replaceChild(div, textarea);
  });

  textarea.addEventListener('keydown', e => {
    if (e.key === 'Escape') textarea.blur();
    if (e.key === 'Enter' && !e.shiftKey) textarea.blur();
  });

  displayEl.parentNode.replaceChild(textarea, displayEl);
  textarea.focus();
  textarea.select();
}

// ─── Video Player ───────────────────────────────────────────────
function togglePlay() {
  const video = document.getElementById('mainVideo');
  if (video.paused) {
    video.play();
  } else {
    video.pause();
  }
}

function seekVideo(event) {
  const video = document.getElementById('mainVideo');
  const bar = document.getElementById('playerProgress');
  const rect = bar.getBoundingClientRect();
  const pct = (event.clientX - rect.left) / rect.width;
  video.currentTime = pct * video.duration;
}

function seekToSegment(time) {
  const video = document.getElementById('mainVideo');
  video.currentTime = time;
  if (video.paused) video.play();
  
  // Switch to player tab
  switchTab('player');
}

function toggleFullscreen() {
  const container = document.getElementById('videoPlayerContainer');
  if (document.fullscreenElement) {
    document.exitFullscreen();
  } else {
    container.requestFullscreen();
  }
}

function onVideoTimeUpdate() {
  const video = document.getElementById('mainVideo');
  const currentTime = video.currentTime;
  const duration = video.duration || 0;

  // Update progress bar
  if (duration > 0) {
    document.getElementById('playerProgressFill').style.width = (currentTime / duration * 100) + '%';
  }

  // Update time display
  document.getElementById('playerTime').textContent = 
    `${formatDuration(currentTime)} / ${formatDuration(duration)}`;

  // Find active segment
  let activeSegId = null;
  for (const seg of currentSegments) {
    if (currentTime >= seg.start && currentTime <= seg.end) {
      activeSegId = seg.id;
      // Show subtitle
      const subText = document.getElementById('subtitleText');
      subText.textContent = seg.translation || seg.text;
      subText.style.display = 'block';
      break;
    }
  }

  if (activeSegId === null) {
    document.getElementById('subtitleText').style.display = 'none';
  }

  // Highlight active segment in list
  document.querySelectorAll('.segment-item').forEach(el => {
    el.classList.remove('active');
  });
  if (activeSegId !== null) {
    const activeEl = document.getElementById(`segment-${activeSegId}`);
    if (activeEl) {
      activeEl.classList.add('active');
      // Auto-scroll
      const container = document.getElementById('segmentsContainer');
      const elTop = activeEl.offsetTop - container.offsetTop;
      if (elTop < container.scrollTop || elTop > container.scrollTop + container.clientHeight - 50) {
        container.scrollTo({ top: elTop - 50, behavior: 'smooth' });
      }
    }
  }
}

// ─── Tab Switching ──────────────────────────────────────────────
function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tabName));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.toggle('active', c.id === `tab-${tabName}`));
}

// ─── Export Functions ───────────────────────────────────────────
async function exportSRT() {
  if (!currentSessionId) return;
  try {
    const resp = await fetch(`${API}/api/export/srt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSessionId,
        format: 'srt',
        use_translation: false,
        convert_diacritics: document.getElementById('convertDiacritics').checked,
        max_line_chars: parseInt(document.getElementById('maxLineChars').value),
      }),
    });
    if (!resp.ok) throw new Error('Export failed');
    downloadBlob(await resp.blob(), 'subtitles.srt');
    toast('SRT exported', 'success');
  } catch (e) {
    toast('Export failed: ' + e.message, 'error');
  }
}

async function exportTranslatedSRT() {
  if (!currentSessionId) return;
  try {
    const resp = await fetch(`${API}/api/export/srt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSessionId,
        format: 'srt',
        use_translation: true,
        convert_diacritics: document.getElementById('convertDiacritics').checked,
        max_line_chars: parseInt(document.getElementById('maxLineChars').value),
      }),
    });
    if (!resp.ok) throw new Error('Export failed');
    downloadBlob(await resp.blob(), 'subtitles_translated.srt');
    toast('Translated SRT exported', 'success');
  } catch (e) {
    toast('Export failed: ' + e.message, 'error');
  }
}

function showDocxModal() {
  document.getElementById('docxModal').classList.remove('hidden');
}

function closeDocxModal() {
  document.getElementById('docxModal').classList.add('hidden');
}

async function exportDOCX() {
  if (!currentSessionId) return;
  try {
    const resp = await fetch(`${API}/api/export/docx`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSessionId,
        format: 'docx',
        use_translation: false,
        convert_diacritics: document.getElementById('convertDiacritics').checked,
        max_line_chars: parseInt(document.getElementById('maxLineChars').value),
        title: document.getElementById('docxTitle').value,
        series: document.getElementById('docxSeries').value,
        episode: document.getElementById('docxEpisode').value,
        translator: document.getElementById('docxTranslator').value,
        editor: document.getElementById('docxEditor').value,
      }),
    });
    if (!resp.ok) throw new Error('Export failed');
    downloadBlob(await resp.blob(), 'subtitles.docx');
    closeDocxModal();
    toast('DOCX exported', 'success');
  } catch (e) {
    toast('Export failed: ' + e.message, 'error');
  }
}

async function copyText() {
  if (!currentSessionId) return;
  try {
    const resp = await fetch(`${API}/api/export/text/${currentSessionId}`);
    const data = await resp.json();
    await navigator.clipboard.writeText(data.text);
    toast('Text copied to clipboard', 'success');
  } catch (e) {
    toast('Failed to copy text', 'error');
  }
}

function copyFullText() {
  const textarea = document.getElementById('fullTextArea');
  navigator.clipboard.writeText(textarea.value).then(() => {
    toast('Text copied!', 'success');
  }).catch(() => {
    textarea.select();
    document.execCommand('copy');
    toast('Text copied!', 'success');
  });
}

// ─── Utilities ──────────────────────────────────────────────────
function formatBytes(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function formatDuration(seconds) {
  if (!seconds || isNaN(seconds)) return '0:00';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  if (h > 0) return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function formatTimestamp(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  const ms = Math.floor((seconds % 1) * 1000);
  return `${m}:${s.toString().padStart(2, '0')}.${ms.toString().padStart(3, '0')}`;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// ─── Toast Notifications ────────────────────────────────────────
function toast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  
  const icons = { success: '✓', error: '✕', warning: '⚠', info: 'ℹ' };
  toast.innerHTML = `<span>${icons[type] || 'ℹ'}</span><span>${escapeHtml(message)}</span>`;
  
  container.appendChild(toast);
  
  setTimeout(() => {
    toast.classList.add('fade-out');
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}
