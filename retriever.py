"""Semantic search within one explicitly selected document collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ingest import DEFAULT_DB_PATH, embed_texts, get_chroma_client


class RetrievalError(Exception):
    """A retrieval failure safe to display to the user."""


def retrieve_chunks(
    question: str, collection_name: str, db_path: str | Path | None = None,
    top_k: int = 4,
) -> list[dict]:
    """Lower cosine distance means greater similarity, not answer confidence."""
    if not question or not question.strip():
        raise RetrievalError("Please enter a question about the document.")
    if not collection_name:
        raise RetrievalError("Process a PDF before asking a question.")
    if not 1 <= top_k <= 4:
        raise RetrievalError("Retrieve between 1 and 4 passages.")
    try:
        collection = get_chroma_client(db_path).get_collection(
            collection_name, embedding_function=None
        )
    except Exception:
        raise RetrievalError(
            "The active document collection is unavailable. Process the PDF again."
        ) from None
    try:
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(
            query_embeddings=embed_texts([question.strip()]),
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        passages = []
        for index, chunk_id in enumerate(result["ids"][0]):
            metadata = result["metadatas"][0][index]
            distance = float(result["distances"][0][index])
            passages.append({
                "text": result["documents"][0][index],
                "page_number": int(metadata["page_number"]),
                "document_filename": metadata["document_filename"],
                "chunk_id": chunk_id,
                "distance": distance,
                "similarity": 1.0 - distance,
            })
        return sorted(passages, key=lambda item: item["distance"])
    except Exception:
        raise RetrievalError(
            "Passage retrieval failed. Check the local model and process the PDF again."
        ) from None


def main() -> int:
    parser = argparse.ArgumentParser(description="Search a previously indexed PDF.")
    parser.add_argument("collection")
    parser.add_argument("question")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    try:
        passages = retrieve_chunks(args.question, args.collection, args.db_path)
        print(json.dumps(passages, indent=2))
        return 0
    except RetrievalError as error:
        print(f"Retrieval error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

