"""Split documents into passages that keep their file name and heading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """One passage of a document.

    `text` starts with the heading path, so a passage such as a single price line
    still says what it is about.
    """

    source: str
    heading: str
    text: str

    @property
    def body(self) -> str:
        """The passage without the heading line."""
        prefix = f"{self.heading}\n" if self.heading else ""
        return self.text[len(prefix) :] if self.text.startswith(prefix) else self.text


_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _words(text: str) -> int:
    return len(text.split())


def _split_blocks(lines: list[str]) -> list[str]:
    """Blank-line separated paragraphs; every bullet is its own block."""
    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line.strip():
            if current:
                blocks.append(" ".join(current))
                current = []
        elif line.lstrip().startswith(("- ", "* ")):
            if current:
                blocks.append(" ".join(current))
            # Lines that follow without a blank line or a new bullet belong to
            # this bullet (a wrapped bullet), so they are collected in `current`.
            current = [line.strip()[2:].strip()]
        else:
            current.append(line.strip())
    if current:
        blocks.append(" ".join(current))
    return blocks


def chunk_markdown(text: str, source: str, max_words: int = 80) -> list[Chunk]:
    """Split Markdown or plain text into passages of about `max_words` words.

    Passages follow headings, so one passage never mixes two sections. Inside a
    section, paragraphs and bullets are grouped until `max_words` is reached.
    A single block longer than `max_words` stays whole, because cutting a
    sentence in half makes a worse passage than a long one.

    Args:
        text: Document text.
        source: File name shown to the user with every answer.
        max_words: Soft limit of words per passage, heading not counted.

    Returns:
        Passages in document order. Empty sections give no passage.
    """
    if max_words < 1:
        raise ValueError(f"max_words must be positive, got {max_words}.")

    title = ""
    heading_path: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            level = len(match.group(1))
            name = match.group(2)
            if level == 1:
                title = name
                heading_path = []
            else:
                heading_path = heading_path[: level - 2] + [name]
            full = " > ".join(p for p in [title, *heading_path] if p)
            sections.append((full, []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, lines in sections:
        group: list[str] = []
        for block in _split_blocks(lines):
            if group and _words(" ".join(group)) + _words(block) > max_words:
                chunks.append(_make(source, heading, group))
                group = []
            group.append(block)
        if group:
            chunks.append(_make(source, heading, group))
    return chunks


def _make(source: str, heading: str, blocks: list[str]) -> Chunk:
    body = "\n".join(blocks)
    text = f"{heading}\n{body}" if heading else body
    return Chunk(source=source, heading=heading, text=text)


def chunk_pdf(path: str | Path, max_words: int = 80) -> list[Chunk]:
    """Split a PDF with a text layer into passages; the heading is the page number.

    Scanned PDFs (pictures of text) have no text layer and give no passages: they
    need OCR first, which this demo does not do.
    """
    from pypdf import PdfReader

    path = Path(path)
    chunks: list[Chunk] = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        for chunk in chunk_markdown(text, path.name, max_words=max_words):
            heading = f"page {number}"
            chunks.append(Chunk(path.name, heading, f"{heading}\n{chunk.body}"))
    return chunks


def load_documents(folder: str | Path, max_words: int = 80) -> list[Chunk]:
    """Read every .md, .txt and .pdf file in `folder` (sorted by name) into passages."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    chunks: list[Chunk] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".pdf" and path.is_file():
            chunks.extend(chunk_pdf(path, max_words=max_words))
        elif path.suffix.lower() in {".md", ".txt"} and path.is_file():
            chunks.extend(
                chunk_markdown(
                    path.read_text(encoding="utf-8"), path.name, max_words=max_words
                )
            )
    if not chunks:
        raise ValueError(
            f"No .md, .txt or text-based .pdf documents with text found in {folder}."
        )
    return chunks
