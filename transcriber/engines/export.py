import logging
import re
from typing import List, Optional
from pathlib import Path
from io import BytesIO

from models import Segment, ExportRequest

logger = logging.getLogger(__name__)


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_ass(seconds: float) -> str:
    """Format seconds to ASS timestamp: H:MM:SS.cc"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int((seconds % 1) * 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def convert_diacritics(text: str) -> str:
    """Convert modern Romanian diacritics to legacy."""
    replacements = {
        "ș": "ş", "Ș": "Ş",
        "ț": "ţ", "Ț": "Ţ",
        "ă": "ă",  # same
        "â": "â",  # same
        "î": "î",  # same
    }
    for modern, legacy in replacements.items():
        text = text.replace(modern, legacy)
    return text


def split_text_lines(text: str, max_chars: int = 42) -> str:
    """Split text into lines respecting max_chars."""
    if len(text) <= max_chars:
        return text
    
    words = text.split()
    lines = []
    current_line = []
    current_len = 0
    
    for word in words:
        if current_len + len(word) + 1 > max_chars and current_line:
            lines.append(" ".join(current_line))
            current_line = [word]
            current_len = len(word)
        else:
            if current_line:
                current_len += 1  # space
            current_line.append(word)
            current_len += len(word)
    
    if current_line:
        lines.append(" ".join(current_line))
    
    return "\n".join(lines)


def generate_srt(
    segments: List[Segment],
    use_translation: bool = False,
    convert_diac: bool = False,
    max_line_chars: int = 42,
) -> str:
    """Generate SRT subtitle content."""
    lines = []
    
    for i, seg in enumerate(segments):
        text = seg.translation if use_translation and seg.translation else seg.text
        
        if convert_diac:
            text = convert_diacritics(text)
        
        text = split_text_lines(text, max_line_chars)
        
        lines.append(str(i + 1))
        lines.append(f"{format_timestamp_srt(seg.start)} --> {format_timestamp_srt(seg.end)}")
        lines.append(text)
        lines.append("")
    
    return "\n".join(lines)


def generate_docx(
    segments: List[Segment],
    use_translation: bool = False,
    convert_diac: bool = False,
    max_line_chars: int = 42,
    title: str = "",
    series: str = "",
    episode: str = "",
    translator: str = "",
    editor: str = "",
) -> bytes:
    """Generate DOCX file for professional translators."""
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    
    doc = Document()
    
    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Arial'
    font.size = Pt(11)
    
    # Title
    if title:
        p = doc.add_heading(title, level=1)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Metadata
    metadata_lines = []
    if series:
        metadata_lines.append(f"Series: {series}")
    if episode:
        metadata_lines.append(f"Episode: {episode}")
    if translator:
        metadata_lines.append(f"Translator: {translator}")
    if editor:
        metadata_lines.append(f"Editor: {editor}")
    
    if metadata_lines:
        for line in metadata_lines:
            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.size = Pt(10)
                run.font.color.rgb = RGBColor(100, 100, 100)
    
    if metadata_lines:
        doc.add_paragraph("")  # spacer
    
    # Table for segments
    table = doc.add_table(rows=1, cols=3)
    table.style = 'Table Grid'
    
    # Header
    header_cells = table.rows[0].cells
    header_cells[0].text = "#"
    header_cells[1].text = "Time"
    header_cells[2].text = "Text"
    
    for cell in header_cells:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.bold = True
                run.font.size = Pt(10)
    
    # Segments
    for i, seg in enumerate(segments):
        text = seg.translation if use_translation and seg.translation else seg.text
        if convert_diac:
            text = convert_diacritics(text)
        text = split_text_lines(text, max_line_chars)
        
        time_str = f"{format_timestamp_srt(seg.start)} --> {format_timestamp_srt(seg.end)}"
        
        row = table.add_row()
        row.cells[0].text = str(i + 1)
        row.cells[1].text = time_str
        row.cells[2].text = text
        
        # Set font size
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(10)
    
    # Set column widths
    for row in table.rows:
        row.cells[0].width = Inches(0.5)
        row.cells[1].width = Inches(1.5)
        row.cells[2].width = Inches(4.5)
    
    # Save to bytes
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.read()
