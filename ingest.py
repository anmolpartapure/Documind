"""Extract PDFs, make page-aware token chunks, and persist CPU embeddings."""
from __future__ import annotations

import argparse
import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import chromadb
import numpy as np
from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR / "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
_model: Any = None
_model_lock = threading.Lock()
_encode_lock = threading.Lock()


class IngestionError(Exception):
    """An ingestion failure safe to display to the user."""


def get_embedding_model() -> Any:
    """Load one shared CPU model lazily; importing downloads nothing."""
    global _model
    with _model_lock:
        if _model is None:
            try:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(
                    EMBEDDING_MODEL, device="cpu",
                    cache_folder=str(PROJECT_DIR / ".cache" / "models"),
                )
            except Exception:
                raise IngestionError(
                    "The embedding model could not be loaded. First use needs "
                    "internet access to download all-MiniLM-L6-v2. Please retry."
                ) from None
    return _model


def get_chroma_client(db_path: str | Path | None = None) -> Any:
    """PersistentClient saves automatically; no persist() call is needed."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path.resolve()))


def extract_pdf(pdf_path: str | Path) -> tuple[list[dict], int]:
    """Return nonblank pages and the original page count, including blanks."""
    path = Path(pdf_path)
    if not path.is_file():
        raise IngestionError("The PDF file was not found. Please upload it again.")
    if path.suffix.lower() != ".pdf":
        raise IngestionError("Please select a file with a .pdf extension.")
    if path.stat().st_size == 0:
        raise IngestionError("This PDF is empty. Please choose another document.")
    try:
        with path.open("rb") as handle:
            reader = PdfReader(handle)
            if reader.is_encrypted and not reader.decrypt(""):
                raise IngestionError(
                    "This PDF is password protected. Upload an unlocked copy."
                )
            page_count = len(reader.pages)
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
                if text:
                    pages.append({"page_number": number, "text": text})
    except IngestionError:
        raise
    except Exception:
        raise IngestionError(
            "The PDF could not be read. It may be corrupted or use unsupported "
            "encryption. Try exporting an unlocked PDF again."
        ) from None
    if not pages:
        raise IngestionError(
            "No extractable text was found. The PDF may be empty or scanned "
            "and require OCR before uploading."
        )
    return pages, page_count


def token_windows(
    text: str, tokenizer: Any, size: int, overlap: int = 0
) -> list[str]:
    """Slice original text by tokenizer offsets, preserving spelling and case.

    Retokenization checks avoid silent truncation if a slice starts inside a
    word and tokenization changes at its edge.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Token size must be positive and overlap smaller than size.")
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, verbose=False,
    )
    offsets = encoded["offset_mapping"]
    windows = []
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        while end > start:
            passage = text[offsets[start][0]:offsets[end - 1][1]].strip()
            if len(tokenizer.encode(
                passage, add_special_tokens=False, truncation=False, verbose=False
            )) <= size:
                break
            end -= 1
        if end == start:
            raise IngestionError("A text segment could not be tokenized safely.")
        if passage:
            windows.append(passage)
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    return windows


def chunk_pages(
    pages: list[dict], filename: str, tokenizer: Any = None,
    chunk_tokens: int = CHUNK_TOKENS, overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict]:
    """Never cross page boundaries: each chunk has one reliable page number."""
    tokenizer = tokenizer or get_embedding_model().tokenizer
    chunks = []
    for page in pages:
        for text in token_windows(
            page["text"], tokenizer, chunk_tokens, overlap_tokens
        ):
            chunks.append({
                "chunk_id": uuid.uuid4().hex,
                "text": text,
                "page_number": page["page_number"],
                "document_filename": filename,
                "chunk_index": len(chunks),
            })
    return chunks


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Embed entire chunks, including text beyond MiniLM's input limit.

    MiniLM accepts about 256 tokens while retrieval chunks contain about 500.
    Smaller segments are encoded in batches; their vectors are averaged then
    normalized. Averaging can dilute specific details and does not model
    relationships across segments. Questions use exactly this same path.
    """
    if not texts:
        return []
    if any(not text.strip() for text in texts):
        raise IngestionError("Cannot embed empty text.")
    model = get_embedding_model()
    tokenizer = model.tokenizer
    content_limit = int(model.max_seq_length) - tokenizer.num_special_tokens_to_add(
        pair=False
    )
    segments, boundaries = [], []
    for text in texts:
        start = len(segments)
        segments.extend(token_windows(text, tokenizer, content_limit))
        boundaries.append((start, len(segments)))
    try:
        with _encode_lock:
            vectors = model.encode(
                segments, batch_size=batch_size, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )
        result = []
        for start, end in boundaries:
            average = np.asarray(vectors[start:end], dtype=np.float32).mean(axis=0)
            norm = float(np.linalg.norm(average))
            if not np.isfinite(norm) or norm == 0:
                raise IngestionError("The embedding model returned an invalid vector.")
            result.append((average / norm).tolist())
        return result
    except IngestionError:
        raise
    except Exception:
        raise IngestionError("Embedding failed. Please retry with a smaller PDF.") from None


def ingest_pdf(
    pdf_path: str | Path, db_path: str | Path | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Create a fresh collection for every upload, even identical filenames."""
    def report(fraction: float, description: str) -> None:
        if progress is not None:
            progress(fraction, description)

    report(0.05, "Extracting PDF text")
    pages, page_count = extract_pdf(pdf_path)
    filename = Path(pdf_path).name
    report(0.15, "Loading the embedding model and splitting pages")
    chunks = chunk_pages(pages, filename)
    report(0.25, "Creating CPU embeddings")
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    name = f"doc_{uuid.uuid4().hex}"
    client = None
    created = False
    try:
        client = get_chroma_client(db_path)
        collection = client.create_collection(
            name=name, embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"document_filename": filename, "embedding_model": EMBEDDING_MODEL},
        )
        created = True
        for start in range(0, len(chunks), 128):
            batch = chunks[start:start + 128]
            collection.add(
                ids=[item["chunk_id"] for item in batch],
                documents=[item["text"] for item in batch],
                embeddings=vectors[start:start + 128],
                metadatas=[{
                    "page_number": item["page_number"],
                    "document_filename": filename,
                    "chunk_index": item["chunk_index"],
                } for item in batch],
            )
    except Exception:
        if created and client is not None:
            try:
                client.delete_collection(name)
            except Exception:
                pass  # Preserve the original failure if cleanup also fails.
        raise IngestionError(
            "The document could not be stored. Check disk space and "
            "write access to the database folder."
        ) from None
    report(1.0, "Document ready")
    return {
        "collection_name": name, "document_filename": filename,
        "num_pages": page_count, "num_chunks": len(chunks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a PDF without an API key.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    try:
        print(json.dumps(ingest_pdf(args.pdf, args.db_path), indent=2))
        return 0
    except IngestionError as error:
        print(f"Ingestion error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

