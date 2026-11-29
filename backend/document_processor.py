"""Document ingestion, validation, text extraction, cleaning, and chunking for StudyMate AI."""

from __future__ import annotations

import re
import uuid
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

from config import settings


class DocumentProcessingError(Exception):
    """Raised when an uploaded study file fails validation or text extraction."""


@dataclass
class TextChunk:
    """A single indexed chunk of a study document."""

    chunk_id: str
    doc_id: str
    document_name: str
    page_number: int | None
    section: str
    chunk_index: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProcessedDocument:
    """Result of validating, extracting, and chunking an uploaded document."""

    doc_id: str
    filename: str
    stored_filename: str
    file_type: str
    file_size: int
    uploaded_at: str
    page_count: int
    chunk_count: int
    char_count: int
    preview_text: str
    sections: list[str]
    chunks: list[TextChunk]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "filename": self.filename,
            "stored_filename": self.stored_filename,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "uploaded_at": self.uploaded_at,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "char_count": self.char_count,
            "preview_text": self.preview_text,
            "sections": self.sections,
        }


_HEADING_PATTERNS = [
    re.compile(
        r"^(?:chapter|unit|module|lecture|topic|section|part|lesson|theorem|definition|appendix)\s+"
        r"[0-9ivxlcdm]+(?:\.[0-9a-z]+)*(?:\s*[:.\-–—]\s*.*)?$",
        re.IGNORECASE,
    ),
    re.compile(r"^#{1,4}\s+(.+)$"),
    re.compile(r"^\d+(?:\.\d+){0,3}[.)]?\s+[A-Z][A-Za-z0-9 ,\-/&()]{2,80}$"),
]


def sanitize_filename(original_name: str) -> str:
    """Return a safe display filename without directory traversal components."""
    name = Path(original_name or "notes").name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip(" .")
    return cleaned or "notes.txt"


def validate_file_bytes(filename: str, raw_bytes: bytes) -> str:
    """Validate extension, file size, and basic file signature/magic bytes."""
    if not raw_bytes:
        raise DocumentProcessingError("Uploaded file is empty.")

    if len(raw_bytes) > settings.MAX_FILE_SIZE_BYTES:
        raise DocumentProcessingError(
            f"File exceeds maximum allowed size of {settings.MAX_FILE_SIZE_MB} MB."
        )

    ext = Path(filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(settings.ALLOWED_EXTENSIONS))
        raise DocumentProcessingError(f"Unsupported file format '{ext}'. Allowed formats: {allowed}.")

    if ext == ".pdf" and not raw_bytes.lstrip().startswith(b"%PDF-"):
        raise DocumentProcessingError("Invalid PDF file: missing %PDF- header.")
    if ext == ".docx" and not raw_bytes.startswith(b"PK"):
        raise DocumentProcessingError("Invalid DOCX file: expected a valid Office Open XML archive.")
    if ext == ".txt" and b"\x00" in raw_bytes[:4096]:
        raise DocumentProcessingError("Invalid TXT file: binary content detected.")

    return ext


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters while preserving paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _detect_heading(line: str) -> str | None:
    """Detect whether a single line looks like a chapter, unit, or topic heading."""
    candidate = line.strip()
    if not candidate or len(candidate) > 110:
        return None
    for idx, pattern in enumerate(_HEADING_PATTERNS):
        match = pattern.match(candidate)
        if match:
            return match.group(1).strip() if idx == 1 else candidate
    letters = [c for c in candidate if c.isalpha()]
    if 4 <= len(letters) <= 70 and candidate == candidate.upper() and not candidate.endswith("."):
        return candidate.title()
    return None


def _extract_pdf_pages(file_path: Path) -> list[tuple[int | None, str]]:
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise DocumentProcessingError(f"Unable to read PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            if reader.decrypt("") == 0:
                raise DocumentProcessingError(
                    "PDF is password-protected. Please upload an unlocked PDF."
                )
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                "PDF is encrypted and could not be unlocked."
            ) from exc

    pages: list[tuple[int | None, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = clean_text(raw)
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def _extract_docx_segments(file_path: Path) -> list[tuple[int | None, str]]:
    try:
        doc = DocxDocument(str(file_path))
    except zipfile.BadZipFile as exc:
        raise DocumentProcessingError("Invalid or corrupted DOCX archive.") from exc
    except Exception as exc:
        raise DocumentProcessingError(f"Unable to read DOCX file: {exc}") from exc

    lines: list[str] = []
    for para in doc.paragraphs:
        txt = clean_text(para.text)
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name and not txt.startswith("#"):
            lines.append(f"## {txt}")
        else:
            lines.append(txt)

    for table in doc.tables:
        for row in table.rows:
            cells = [clean_text(cell.text).replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                lines.append(row_text)

    combined = clean_text("\n\n".join(lines))
    return [(None, combined)] if combined else []


def _extract_txt_segments(file_path: Path) -> list[tuple[int | None, str]]:
    raw_bytes = file_path.read_bytes()
    decoded = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        raise DocumentProcessingError("Could not decode TXT file as readable text.")

    cleaned = clean_text(decoded)
    return [(None, cleaned)] if cleaned else []


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split oversized paragraphs at sentence/word boundaries with overlap."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = text[start:end]
            split_pos = max(
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
            )
            if split_pos > int(chunk_size * 0.45):
                end = start + split_pos + 1
            else:
                space_pos = window.rfind(" ")
                if space_pos > int(chunk_size * 0.45):
                    end = start + space_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def _chunk_segments(
    segments: list[tuple[int | None, str]],
    doc_id: str,
    document_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[TextChunk], list[str]]:
    """Build overlapping, section-aware chunks from extracted page/text segments."""
    chunks: list[TextChunk] = []
    sections: list[str] = []
    seen_sections: set[str] = set()
    current_section = "General"
    chunk_index = 0

    for page_num, text in segments:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        units: list[tuple[str, str]] = []

        for para in paragraphs:
            lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
            if lines:
                first_heading = _detect_heading(lines[0])
                if first_heading:
                    current_section = first_heading
                    if current_section not in seen_sections:
                        seen_sections.add(current_section)
                        sections.append(current_section)
                    if len(lines) == 1:
                        continue
                    para = "\n".join(lines[1:]).strip()
            if para:
                units.append((current_section, para))

        buffer_text = ""
        buffer_section = current_section

        def flush_buffer() -> None:
            nonlocal buffer_text, chunk_index
            if not buffer_text.strip():
                buffer_text = ""
                return
            for piece in _split_long_text(buffer_text.strip(), chunk_size, chunk_overlap):
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_{chunk_index}",
                        doc_id=doc_id,
                        document_name=document_name,
                        page_number=page_num,
                        section=buffer_section,
                        chunk_index=chunk_index,
                        text=piece,
                    )
                )
                chunk_index += 1
            buffer_text = ""

        for sec, para in units:
            if not buffer_text:
                buffer_section = sec
                buffer_text = para
                continue

            candidate = f"{buffer_text}\n\n{para}"
            if sec == buffer_section and len(candidate) <= chunk_size:
                buffer_text = candidate
            else:
                flush_buffer()
                buffer_section = sec
                buffer_text = para

        flush_buffer()

    return chunks, sections


def process_uploaded_document(
    filename: str,
    raw_bytes: bytes,
    upload_dir: Path | None = None,
) -> ProcessedDocument:
    """Validate, save, extract, clean, and chunk a study document."""
    safe_name = sanitize_filename(filename)
    ext = validate_file_bytes(safe_name, raw_bytes)

    doc_id = uuid.uuid4().hex[:12]
    target_dir = upload_dir or settings.UPLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{doc_id}_{safe_name}"
    stored_path = target_dir / stored_filename
    stored_path.write_bytes(raw_bytes)

    try:
        if ext == ".pdf":
            segments = _extract_pdf_pages(stored_path)
            page_count = len(PdfReader(str(stored_path)).pages)
        elif ext == ".docx":
            segments = _extract_docx_segments(stored_path)
            page_count = max(1, len(segments))
        else:
            segments = _extract_txt_segments(stored_path)
            page_count = 1

        if not segments:
            raise DocumentProcessingError(
                "No readable text was found in the uploaded file. "
                "If this is a scanned PDF, please run OCR before uploading."
            )

        chunks, sections = _chunk_segments(
            segments=segments,
            doc_id=doc_id,
            document_name=safe_name,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        if not chunks:
            raise DocumentProcessingError("Document text could not be segmented into chunks.")

        full_text = "\n\n".join(seg_text for _, seg_text in segments)
        preview_text = full_text[:2500] + ("\n\n...[preview truncated]" if len(full_text) > 2500 else "")

        return ProcessedDocument(
            doc_id=doc_id,
            filename=safe_name,
            stored_filename=stored_filename,
            file_type=ext.lstrip(".").upper(),
            file_size=len(raw_bytes),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            page_count=page_count,
            chunk_count=len(chunks),
            char_count=len(full_text),
            preview_text=preview_text,
            sections=sections[:40],
            chunks=chunks,
        )
    except Exception:
        if stored_path.exists():
            stored_path.unlink(missing_ok=True)
        raise
