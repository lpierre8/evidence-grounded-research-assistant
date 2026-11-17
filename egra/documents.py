from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import pymupdf

from .models import Chunk


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _windows(text: str, size: int, overlap: int) -> Iterable[str]:
    words = text.split()
    if not words:
        return
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        window = words[start : start + size]
        if window:
            yield " ".join(window)
        if start + size >= len(words):
            break


def _chunk_id(document: str, page: int, position: int, text: str) -> str:
    digest = hashlib.sha1(f"{document}|{page}|{position}|{text}".encode()).hexdigest()[:10]
    return f"S-{digest}"


def parse_pdf(path: str | Path, chunk_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    path = Path(path)
    chunks: list[Chunk] = []
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = _clean(page.get_text("text"))
            for position, window in enumerate(_windows(text, chunk_words, overlap_words)):
                chunks.append(
                    Chunk(
                        id=_chunk_id(path.name, page_number, position, window),
                        document=path.name,
                        page=page_number,
                        text=window,
                    )
                )
    return chunks


def parse_pdf_bytes(
    name: str,
    data: bytes,
    chunk_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = _clean(page.get_text("text"))
            for position, window in enumerate(_windows(text, chunk_words, overlap_words)):
                chunks.append(
                    Chunk(
                        id=_chunk_id(name, page_number, position, window),
                        document=name,
                        page=page_number,
                        text=window,
                    )
                )
    return chunks


def parse_text(path: str | Path, chunk_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    path = Path(path)
    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    return [
        Chunk(
            id=_chunk_id(path.name, 1, position, window),
            document=path.name,
            page=1,
            text=window,
        )
        for position, window in enumerate(_windows(text, chunk_words, overlap_words))
    ]


def parse_document(path: str | Path) -> list[Chunk]:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".txt", ".md"}:
        return parse_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def parse_upload(name: str, data: bytes) -> list[Chunk]:
    """Parse an uploaded document without writing it to the filesystem."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf_bytes(name, data)
    if suffix in {".txt", ".md"}:
        text = _clean(data.decode("utf-8", errors="replace"))
        return [
            Chunk(
                id=_chunk_id(name, 1, position, window),
                document=name,
                page=1,
                text=window,
            )
            for position, window in enumerate(_windows(text, 220, 40))
        ]
    raise ValueError(f"Unsupported file type: {suffix}")

