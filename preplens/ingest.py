"""Turn documents into chunks and load them into the vector store.

Usage:
    python -m preplens.ingest data/raw --reset
    python -m preplens.ingest book.pdf --subject Polity --source "NCERT Class 11" --exam UPSC,UPPCS
"""

from __future__ import annotations

import argparse
from pathlib import Path

from preplens.config import get_settings
from preplens.retriever import ChromaRetriever, ChunkRecord

TEXT_EXTENSIONS = {".txt", ".md"}
PDF_EXTENSIONS = {".pdf"}


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split an optional `---` key: value `---` header from the body of a text file."""
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta: dict[str, str] = {}
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return meta, "\n".join(lines[index + 1 :]).strip()
        if ":" in lines[index]:
            key, value = lines[index].split(":", 1)
            meta[key.strip().lower()] = value.strip()
    return {}, raw  # header never closed: treat everything as body


def chunk_text(text: str, chunk_words: int = 220, overlap: int = 40) -> list[str]:
    """Split text into overlapping word windows."""
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def parse_exam_tags(exam: str) -> set[str]:
    tags = {part.strip().lower() for part in exam.split(",") if part.strip()}
    return tags or {"upsc", "uppcs"}


def read_document(path: Path) -> tuple[dict[str, str], str]:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return parse_front_matter(path.read_text(encoding="utf-8"))
    if suffix in PDF_EXTENSIONS:
        import fitz  # PyMuPDF

        with fitz.open(path) as document:
            return {}, "\n".join(page.get_text() for page in document)
    raise ValueError(f"Unsupported file type: {path.name}")


def build_records(
    path: Path,
    subject: str = "General",
    source: str = "Unspecified",
    exam: str = "UPSC,UPPCS",
    chunk_words: int = 220,
    overlap: int = 40,
) -> list[ChunkRecord]:
    meta, body = read_document(path)
    subject = meta.get("subject", subject)
    source = meta.get("source", source)
    exam = meta.get("exam", exam)
    tags = parse_exam_tags(exam)

    records: list[ChunkRecord] = []
    for index, chunk in enumerate(chunk_text(body, chunk_words, overlap)):
        metadata = {
            "source": source,
            "subject": subject,
            "exam": ",".join(sorted(tags)),
            "exam_upsc": "upsc" in tags,
            "exam_uppcs": "uppcs" in tags,
            "file": path.name,
            "chunk_index": index,
        }
        if meta.get("date"):
            metadata["as_of"] = meta["date"]
        records.append(ChunkRecord(id=f"{path.stem}-{index:04d}", text=chunk, metadata=metadata))
    return records


def find_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    supported = TEXT_EXTENSIONS | PDF_EXTENSIONS
    return sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in supported and not p.name.upper().startswith("README")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load documents into the PrepLens knowledge base.")
    parser.add_argument("path", help="A file or a folder of .md/.txt/.pdf files")
    parser.add_argument("--subject", default="General")
    parser.add_argument("--source", default="Unspecified")
    parser.add_argument("--exam", default="UPSC,UPPCS", help="Comma-separated: UPSC, UPPCS")
    parser.add_argument("--reset", action="store_true", help="Empty the knowledge base first")
    args = parser.parse_args(argv)

    settings = get_settings()
    retriever = ChromaRetriever(settings.chroma_path, settings.top_k, settings.min_score)
    if args.reset:
        retriever.reset()

    files = find_files(Path(args.path))
    if not files:
        print(f"No supported files found in {args.path}")
        return 1

    total = 0
    for file in files:
        records = build_records(
            file, args.subject, args.source, args.exam, settings.chunk_words, settings.chunk_overlap
        )
        retriever.add(records)
        total += len(records)
        print(f"{file.name}: {len(records)} chunks")
    print(f"Done. {total} chunks added; knowledge base now holds {retriever.count()} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
