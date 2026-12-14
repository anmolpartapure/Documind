"""Inspect retrieval and answer formatting; this is not semantic accuracy scoring."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from chat import NO_ANSWER, answer_question, validate_citations
from ingest import ingest_pdf
from retriever import retrieve_chunks

DEFAULT_QUESTIONS = Path(__file__).with_name("test_questions.json")


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Reject malformed evaluation input before downloading models or ingesting."""
    try:
        questions = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Could not read the questions file. Supply a valid UTF-8 JSON file.") from error
    if not isinstance(questions, list) or not questions:
        raise ValueError("The questions file must contain a nonempty JSON list.")
    for item in questions:
        if not isinstance(item, dict) or not isinstance(item.get("question"), str):
            raise ValueError("Each evaluation entry must contain a question string.")
        if not item["question"].strip():
            raise ValueError("Evaluation questions cannot be empty.")
        pages = item.get("expected_pages", [])
        if not isinstance(pages, list) or any(type(page) is not int or page < 1 for page in pages):
            raise ValueError("expected_pages must be a list of positive PDF page numbers.")
        if type(item.get("answerable", True)) is not bool:
            raise ValueError("answerable must be true or false.")
    return questions


def evaluate_questions(
    pdf_path: str | Path,
    questions_path: str | Path = DEFAULT_QUESTIONS,
    retrieval_only: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate independent questions against one newly created collection.

    Expected pages pass only when all supplied pages appear in the retrieved
    set. Empty expected_pages is skipped, not counted as a success.
    """
    questions = load_questions(questions_path)
    document = ingest_pdf(pdf_path, db_path=db_path)
    mode = "retrieval only (no Claude requests)" if retrieval_only else "retrieval and Claude"
    print(f"Document: {document['document_filename']} | Mode: {mode}")
    print(f"Collection: {document['collection_name']}")
    summary: dict[str, Any] = {
        "mode": mode, "total_questions": len(questions), "successful_questions": 0,
        "failed_questions": 0, "citation_valid": 0, "citation_checks": 0,
        "expected_page_hits": 0, "expected_page_checks": 0,
        "abstention_hits": 0, "abstention_checks": 0, "results": [],
    }
    elapsed_times = []
    for number, item in enumerate(questions, start=1):
        started = time.perf_counter()
        print(f"\nQuestion {item.get('id', number)}: {item['question']}")
        result: dict[str, Any] = {"question": item["question"], "error": False}
        expected_pages = set(item.get("expected_pages", []))
        expects_abstention = not retrieval_only and item.get("answerable", True) is False
        summary["expected_page_checks"] += int(bool(expected_pages))
        summary["abstention_checks"] += int(expects_abstention)
        try:
            sources = retrieve_chunks(item["question"], document["collection_name"], db_path=db_path)
            pages = {int(source["page_number"]) for source in sources}
            result["source_pages"] = sorted(pages)
            print(f"Retrieved PDF pages: {sorted(pages)}")
            for source in sources:
                print(f"  Page {source['page_number']}: cosine distance={source['distance']:.4f}; "
                      f"cosine similarity={source['similarity']:.4f}")
            if expected_pages:
                passed = expected_pages.issubset(pages)
                summary["expected_page_hits"] += int(passed)
                result["expected_pages_retrieved"] = passed
                print(f"Expected pages {sorted(expected_pages)} all retrieved: {passed}")
            if retrieval_only:
                result["answer"] = None
                print("Answer: skipped in retrieval-only mode.")
            else:
                response = answer_question(item["question"], sources)
                result.update(answer=response.answer, error=response.error)
                print(f"Answer: {response.answer}")
                # API/configuration failures are errors, not measured answers.
                if not response.error:
                    valid = validate_citations(response.answer, sources)
                    summary["citation_checks"] += 1
                    summary["citation_valid"] += int(valid)
                    result["citation_valid"] = valid
                    print(f"Citation formatting and retrieved-page membership: {valid}")
                if expects_abstention:
                    abstained = not response.error and response.answer.strip() == NO_ANSWER
                    summary["abstention_hits"] += int(abstained)
                    result["correct_abstention"] = abstained
                    print(f"Expected abstention: {abstained}")
            summary["failed_questions" if result["error"] else "successful_questions"] += 1
        except Exception:
            # Never print raw service exceptions; they may contain private inputs.
            result.update(error=True, answer="Could not process this evaluation question.")
            summary["failed_questions"] += 1
            print(result["answer"])
        elapsed = time.perf_counter() - started
        elapsed_times.append(elapsed)
        result["response_time_seconds"] = round(elapsed, 4)
        summary["results"].append(result)
        print(f"Response time: {elapsed:.2f}s")

    summary["avg_response_time_seconds"] = sum(elapsed_times) / len(elapsed_times)
    print("\nEvaluation summary")
    print(f"Total questions: {summary['total_questions']}")
    print(f"Successfully processed: {summary['successful_questions']}")
    print(f"Failed questions: {summary['failed_questions']}")
    for label, hits, checks in [
        ("Citation validity", "citation_valid", "citation_checks"),
        ("Expected-page retrieval", "expected_page_hits", "expected_page_checks"),
        ("Correct abstention", "abstention_hits", "abstention_checks"),
    ]:
        value = f"{summary[hits]}/{summary[checks]}" if summary[checks] else "not evaluated"
        print(f"{label}: {value}")
    print(f"Average response time (excluding ingestion): {summary['avg_response_time_seconds']:.2f}s")
    print("Semantic answer accuracy was not measured. expected_answer is for manual review.")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Text-based PDF to ingest")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS,
                        help="Editable evaluation questions JSON")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Skip Claude completely; otherwise configured API calls may incur costs")
    parser.add_argument("--db-path", type=Path, default=None, help="Optional local Chroma directory")
    args = parser.parse_args()
    try:
        summary = evaluate_questions(args.pdf, args.questions, args.retrieval_only, args.db_path)
    except ValueError as error:
        print(f"Evaluation error: {error}")
        return 1
    except Exception:
        print("Evaluation could not start. Check the PDF, local database, and embedding model availability.")
        return 1
    return int(summary["failed_questions"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())