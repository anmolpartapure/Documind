"""Local regression tests: real PDFs/Chroma, deterministic fake embeddings.

No network, Claude credentials, paid requests, or model download is required.
Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, NameObject, NumberObject,
)

import ingest
import retriever


class WordTokenizer:
    """Minimal deterministic tokenizer for testing token boundaries."""

    def __call__(self, text, **kwargs):
        spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}

    def encode(self, text, **kwargs):
        return text.split()

    def num_special_tokens_to_add(self, pair=False):
        return 2


class FakeModel:
    tokenizer = WordTokenizer()
    max_seq_length = 10

    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        result = []
        for text in texts:
            vector = np.zeros(384, dtype=np.float32)
            for token in text.lower().split():
                index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:2]) % 384
                vector[index] += 1
            vector /= np.linalg.norm(vector)
            result.append(vector)
        return np.asarray(result)


def make_pdf(path: Path, pages: list[str], password: str | None = None,
             image_only: bool = False) -> None:
    """Create genuine PDF text streams without adding a PDF-writing dependency."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=600, height=800)
        resources = DictionaryObject()
        stream = DecodedStreamObject()
        if image_only:
            image = DecodedStreamObject()
            image.set_data(bytes([200, 200, 200]))
            image.update({
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Image"),
                NameObject("/Width"): NumberObject(1),
                NameObject("/Height"): NumberObject(1),
                NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
                NameObject("/BitsPerComponent"): NumberObject(8),
            })
            resources[NameObject("/XObject")] = DictionaryObject({
                NameObject("/Im1"): writer._add_object(image),
            })
            stream.set_data(b"q 500 0 0 700 40 40 cm /Im1 Do Q")
        else:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            resources[NameObject("/Font")] = DictionaryObject({
                NameObject("/F1"): writer._add_object(font),
            })
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 40 740 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    with path.open("wb") as handle:
        writer.write(handle)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.directory = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_valid_text_and_original_page_numbers(self):
        path = self.directory / "valid.pdf"
        make_pdf(path, ["First   page.", "", "Third page."])
        pages, count = ingest.extract_pdf(path)
        self.assertEqual(count, 3)
        self.assertEqual(pages, [
            {"page_number": 1, "text": "First page."},
            {"page_number": 3, "text": "Third page."},
        ])

    def test_empty_file_and_zero_page_pdf(self):
        path = self.directory / "empty.pdf"
        path.write_bytes(b"")
        with self.assertRaisesRegex(ingest.IngestionError, "empty"):
            ingest.extract_pdf(path)
        make_pdf(path, [])
        with self.assertRaisesRegex(ingest.IngestionError, "No extractable text"):
            ingest.extract_pdf(path)

    def test_blank_and_image_only_scanned_pdf_explain_ocr(self):
        for scanned in (False, True):
            with self.subTest(scanned=scanned):
                path = self.directory / "scan.pdf"
                make_pdf(path, [""], image_only=scanned)
                with self.assertRaisesRegex(ingest.IngestionError, "OCR"):
                    ingest.extract_pdf(path)

    def test_corrupted_pdf_friendly_failure(self):
        path = self.directory / "corrupted.pdf"
        path.write_bytes(b"%PDF-1.7\nbroken file")
        with self.assertRaisesRegex(ingest.IngestionError, "corrupted"):
            ingest.extract_pdf(path)

    def test_encrypted_pdf_friendly_failure(self):
        path = self.directory / "encrypted.pdf"
        make_pdf(path, ["Secret"], password="test-password")
        with self.assertRaisesRegex(ingest.IngestionError, "password protected"):
            ingest.extract_pdf(path)

    def test_missing_and_wrong_extension(self):
        with self.assertRaisesRegex(ingest.IngestionError, "not found"):
            ingest.extract_pdf(self.directory / "missing.pdf")
        path = self.directory / "document.txt"
        path.write_text("text")
        with self.assertRaisesRegex(ingest.IngestionError, ".pdf extension"):
            ingest.extract_pdf(path)


class ChunkAndEmbeddingTests(unittest.TestCase):
    def test_500_token_size_50_token_overlap_and_page_metadata(self):
        words = [f"word{number}" for number in range(1100)]
        chunks = ingest.chunk_pages([
            {"page_number": 2, "text": " ".join(words)},
            {"page_number": 5, "text": "Original CASE preserved"},
        ], "test.pdf", tokenizer=WordTokenizer())
        self.assertEqual([len(item["text"].split()) for item in chunks], [500, 500, 200, 3])
        self.assertEqual(chunks[0]["text"].split()[-50:], chunks[1]["text"].split()[:50])
        self.assertEqual(chunks[1]["text"].split()[-50:], chunks[2]["text"].split()[:50])
        self.assertEqual([item["page_number"] for item in chunks], [2, 2, 2, 5])
        self.assertEqual(chunks[-1]["text"], "Original CASE preserved")
        self.assertEqual(len({item["chunk_id"] for item in chunks}), 4)
        self.assertEqual([item["chunk_index"] for item in chunks], [0, 1, 2, 3])

    def test_empty_chunks_and_invalid_window_configuration(self):
        self.assertEqual(ingest.token_windows("   ", WordTokenizer(), 500, 50), [])
        with self.assertRaises(ValueError):
            ingest.token_windows("text", WordTokenizer(), 50, 50)

    def test_embeddings_cover_tail_fit_model_and_are_normalized_384d(self):
        model = FakeModel()
        text = " ".join(f"token{index}" for index in range(19))
        with patch.object(ingest, "get_embedding_model", return_value=model):
            result = ingest.embed_texts([text, "second input"])
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 384)
        self.assertTrue(all(len(segment.split()) <= 8 for segment in model.seen))
        self.assertEqual(" ".join(model.seen[:3]), text)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1, 1], atol=1e-6)
        segment_vectors = FakeModel().encode(model.seen[:3])
        expected = segment_vectors.mean(axis=0)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(result[0], expected, atol=1e-6)
        self.assertEqual(ingest.embed_texts([]), [])
        with self.assertRaisesRegex(ingest.IngestionError, "empty"):
            ingest.embed_texts([" "])


class ChromaIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.directory = Path(cls.temp.name)
        cls.db = cls.directory / "database"
        first_dir, second_dir = cls.directory / "first", cls.directory / "second"
        first_dir.mkdir()
        second_dir.mkdir()
        cls.first_pdf = first_dir / "same-name.pdf"
        cls.second_pdf = second_dir / "same-name.pdf"
        make_pdf(cls.first_pdf, [
            "alpha apples orchard.", "beta bananas harvest.", "gamma grapes vineyard.",
            "delta dates palm.", "epsilon elderberries fruit.", "zeta zucchini garden.",
        ])
        make_pdf(cls.second_pdf, ["Private second document contains only satellites."])
        with patch.object(ingest, "get_embedding_model", return_value=FakeModel()):
            cls.first = ingest.ingest_pdf(cls.first_pdf, cls.db)
            cls.second = ingest.ingest_pdf(cls.second_pdf, cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.model_patch = patch.object(ingest, "get_embedding_model", return_value=FakeModel())
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def test_ingestion_metadata_and_collection_isolation_same_filename(self):
        self.assertNotEqual(self.first["collection_name"], self.second["collection_name"])
        self.assertEqual(self.first["num_pages"], 6)
        self.assertEqual(self.first["num_chunks"], 6)
        self.assertEqual(self.second["num_chunks"], 1)
        first = retriever.retrieve_chunks("satellites", self.first["collection_name"], self.db)
        second = retriever.retrieve_chunks("apples", self.second["collection_name"], self.db)
        self.assertTrue(all("satellites" not in row["text"] for row in first))
        self.assertTrue(all("satellites" in row["text"] for row in second))
        self.assertTrue(all(row["document_filename"] == "same-name.pdf" for row in first))

    def test_top_four_sorted_distance_and_fewer_available(self):
        results = retriever.retrieve_chunks("apples orchard", self.first["collection_name"], self.db)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0]["page_number"], 1)
        self.assertEqual([row["distance"] for row in results],
                         sorted(row["distance"] for row in results))
        for row in results:
            self.assertAlmostEqual(row["similarity"], 1 - row["distance"])
        self.assertEqual(len(retriever.retrieve_chunks(
            "satellites", self.second["collection_name"], self.db
        )), 1)

    def test_persistence_reopened_in_separate_python_process(self):
        script = (
            "import json,sys,chromadb;"
            "c=chromadb.PersistentClient(path=sys.argv[1]);"
            "d=c.get_collection(sys.argv[2],embedding_function=None);"
            "print(json.dumps({'count':d.count(),'pages':"
            "[m['page_number'] for m in d.get()['metadatas']]}))"
        )
        process = subprocess.run(
            [sys.executable, "-c", script, str(self.db), self.first["collection_name"]],
            capture_output=True, text=True, check=True, timeout=90,
        )
        result = json.loads(process.stdout.strip().splitlines()[-1])
        self.assertEqual(result["count"], 6)
        self.assertEqual(sorted(result["pages"]), [1, 2, 3, 4, 5, 6])
        self.assertTrue((self.db / "chroma.sqlite3").is_file())

    def test_empty_question_missing_collection_and_empty_collection(self):
        with self.assertRaisesRegex(retriever.RetrievalError, "enter a question"):
            retriever.retrieve_chunks(" ", self.first["collection_name"], self.db)
        with self.assertRaisesRegex(retriever.RetrievalError, "Process a PDF"):
            retriever.retrieve_chunks("question", "", self.db)
        with self.assertRaisesRegex(retriever.RetrievalError, "unavailable"):
            retriever.retrieve_chunks("question", "missing-collection", self.db)
        client = ingest.get_chroma_client(self.db)
        collection = client.get_or_create_collection(
            "empty-test-collection", embedding_function=None
        )
        self.assertEqual(retriever.retrieve_chunks("question", collection.name, self.db), [])

    def test_retrieval_backend_failure_has_no_raw_exception(self):
        with patch.object(retriever, "embed_texts", side_effect=RuntimeError("secret detail")):
            with self.assertRaises(retriever.RetrievalError) as caught:
                retriever.retrieve_chunks("question", self.first["collection_name"], self.db)
        self.assertNotIn("secret detail", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

