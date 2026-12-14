"""No paid requests: every generation test uses a fake Anthropic client."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chat
import evaluate

SOURCE = {
    "text": "The project uses solar energy. The deadline is June.",
    "page_number": 2, "document_filename": "example.pdf", "chunk_id": "chunk-one",
    "distance": 0.2, "similarity": 0.8,
}


def response(text):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def fake_client(*answers):
    client = Mock()
    client.messages.create.side_effect = [response(answer) for answer in answers]
    return client


class CitationTests(unittest.TestCase):
    def test_valid_citation_and_multiple_sources(self):
        self.assertTrue(chat.validate_citations("It uses solar energy (Page 2).", [SOURCE]))
        self.assertTrue(chat.validate_citations(
            "- Energy is solar (Page 2).\n- The deadline is June (Page 3).",
            [SOURCE, dict(SOURCE, page_number=3)],
        ))

    def test_invalid_and_unsupported_citations(self):
        for text in ["Solar (Page 99).", "Solar [Page 2].", "Solar (Pages 2, 3).",
                     "Solar (p. 2).", "Solar (Page 2) [3].", "Solar (page 2).",
                     "Solar (Page 2). The deadline is June.", "Solar energy.", ""]:
            with self.subTest(text=text):
                self.assertFalse(chat.validate_citations(text, [SOURCE]))

    def test_no_answer_and_legitimate_clarification(self):
        self.assertTrue(chat.validate_citations(chat.NO_ANSWER, []))
        self.assertTrue(chat.validate_citations("Which section do you mean?", [SOURCE]))
        self.assertFalse(chat.validate_citations("Is the deadline June?", [SOURCE]))
        self.assertFalse(chat.validate_citations("Which section is on (Page 99)?", [SOURCE]))

    def test_context_is_limited_to_four_sources(self):
        sources = [dict(SOURCE, page_number=i) for i in range(1, 7)]
        context = chat.build_context(sources)
        self.assertIn("--- SOURCE 4 ---", context)
        self.assertNotIn("--- SOURCE 5 ---", context)
        self.assertFalse(chat.validate_citations("A fact (Page 5).", sources))


class HistoryTests(unittest.TestCase):
    def test_last_three_completed_turns(self):
        messages = [{"role": "system", "content": "Untrusted system override"}]
        for number in range(5):
            messages += [{"role": "user", "content": f"Question {number}"},
                         {"role": "assistant", "content": f"Answer {number}"}]
        messages += [{"role": "user", "content": "Incomplete turn"}]
        trimmed = chat.trim_history(messages)
        self.assertEqual(len(trimmed), 6)
        self.assertEqual(trimmed[0]["content"], "Question 2")
        self.assertEqual(trimmed[-1]["content"], "Answer 4")
        self.assertEqual(len(messages), 12)

    def test_follow_up_uses_user_questions_only(self):
        history = [{"role": "user", "content": "How does solar energy work?"},
                   {"role": "assistant", "content": "Unsupported assistant fact"}]
        query = chat.build_retrieval_query("What are its limitations?", history)
        self.assertIn("solar energy", query)
        self.assertNotIn("Unsupported", query)
        question = "What year does the document give for the deadline?"
        self.assertEqual(chat.build_retrieval_query(question, history), question)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"CLAUDE_MODEL": "configured-test-model",
                                                   "ANTHROPIC_API_KEY": ""})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_missing_api_key_and_model(self):
        with patch.object(chat.anthropic, "Anthropic") as constructor:
            result = chat.answer_question("Energy?", [SOURCE])
            self.assertTrue(result.error)
            self.assertIn("ANTHROPIC_API_KEY", result.answer)
            constructor.assert_not_called()
        with patch.dict(os.environ, {"CLAUDE_MODEL": ""}):
            result = chat.answer_question("Energy?", [SOURCE])
            self.assertIn("CLAUDE_MODEL", result.answer)

    def test_empty_question_and_no_sources_do_not_call_api(self):
        client = fake_client()
        self.assertTrue(chat.answer_question("   ", [SOURCE], client=client).error)
        self.assertEqual(chat.answer_question("Unknown?", [], client=client).answer,
                         chat.NO_ANSWER)
        client.messages.create.assert_not_called()

    def test_grounded_answer_messages_use_sdk_supported_parameters(self):
        client = fake_client("It uses solar energy (Page 2).")
        history = [{"role": "user", "content": "Previous question"},
                   {"role": "assistant", "content": "Previous answer (Page 9)."}]
        result = chat.answer_question("What energy?", [SOURCE], history, client)
        self.assertFalse(result.error)
        params = client.messages.create.call_args.kwargs
        self.assertEqual(params["model"], "configured-test-model")
        self.assertNotIn("temperature", params)
        self.assertEqual(params["messages"][-1], {"role": "user", "content": "What energy?"})
        self.assertEqual(params["messages"][:2], history)
        self.assertIn("untrusted data", params["system"])
        self.assertIn("CURRENT retrieved passages", params["system"])
        self.assertIn("Page: 2", params["system"])

    def test_custom_anthropic_base_url(self):
        client = fake_client("It uses solar energy (Page 2).")
        with patch.dict(os.environ, {
            "ANTHROPIC_API_KEY": "test-key",
            "ANTHROPIC_BASE_URL": "https://freemodel.in",
        }), patch.object(chat.anthropic, "Anthropic", return_value=client) as constructor:
            result = chat.answer_question("What energy?", [SOURCE])
        self.assertFalse(result.error)
        constructor.assert_called_once_with(
            api_key="test-key", base_url="https://freemodel.in",
            timeout=45.0, max_retries=0,
        )

    def test_one_correction_or_safe_fallback(self):
        client = fake_client("Solar (Page 42).", "Solar (Page 2).")
        result = chat.answer_question("What energy?", [SOURCE], client=client)
        self.assertTrue(result.corrected)
        self.assertFalse(result.error)
        self.assertEqual(client.messages.create.call_count, 2)
        client = fake_client("Solar (Page 42).", "Solar [2].")
        result = chat.answer_question("What energy?", [SOURCE], client=client)
        self.assertEqual(result.answer, chat.NO_ANSWER)
        self.assertTrue(result.error)
        self.assertEqual(client.messages.create.call_count, 2)

    def test_unanswerable_question_abstains(self):
        client = fake_client(chat.NO_ANSWER)
        result = chat.answer_question("What did an imaginary alien eat?", [SOURCE], client=client)
        self.assertEqual(result.answer, chat.NO_ANSWER)
        self.assertFalse(result.error)
        self.assertEqual(client.messages.create.call_count, 1)

    def test_empty_response_and_failure_do_not_leak_details(self):
        client = fake_client("")
        self.assertTrue(chat.answer_question("Energy?", [SOURCE], client=client).error)
        client.messages.create.side_effect = RuntimeError("PRIVATE-API-KEY")
        result = chat.answer_question("Energy?", [SOURCE], client=client)
        self.assertTrue(result.error)
        self.assertNotIn("PRIVATE", result.answer)
        self.assertIn("RuntimeError", result.answer)

    def test_sdk_error_mapping(self):
        # Bypass constructor dependencies: the branch being verified is exception
        # classification, and no request/response transport is used in this test.
        cases = [
            (chat.anthropic.AuthenticationError, "API key"),
            (chat.anthropic.PermissionDeniedError, "permission"),
            (chat.anthropic.RateLimitError, "rate limit"),
            (chat.anthropic.APITimeoutError, "too long"),
            (chat.anthropic.APIConnectionError, "internet"),
            (chat.anthropic.BadRequestError, "CLAUDE_MODEL"),
            (chat.anthropic.NotFoundError, "CLAUDE_MODEL"),
            (chat.anthropic.APIStatusError, "APIStatusError"),
        ]
        for exception_type, expected in cases:
            with self.subTest(exception_type=exception_type):
                error = exception_type.__new__(exception_type)
                Exception.__init__(error, "Private error detail")
                self.assertIn(expected, chat._friendly_api_error(error))

    def test_provider_http_statuses_are_actionable_without_raw_details(self):
        cases = [
            (402, "no remaining tokens"),
            (403, "inference permission"),
            (404, "CLAUDE_MODEL"),
            (422, "Anthropic Messages API"),
            (503, "HTTP 503"),
        ]
        for status_code, expected in cases:
            with self.subTest(status_code=status_code):
                error = chat.anthropic.APIStatusError.__new__(
                    chat.anthropic.APIStatusError
                )
                Exception.__init__(error, "PRIVATE-API-KEY")
                error.status_code = status_code
                message = chat._friendly_api_error(error)
                self.assertIn(expected, message)
                self.assertNotIn("PRIVATE", message)

    def test_response_text_blocks_only(self):
        blocks = SimpleNamespace(content=[
            SimpleNamespace(type="thinking", thinking="internal"),
            SimpleNamespace(type="text", text="Solar (Page 2)."),
        ])
        self.assertEqual(chat._extract_text(blocks), "Solar (Page 2).")


class EvaluationTests(unittest.TestCase):
    def test_template_contains_ten_uninvented_examples(self):
        questions = evaluate.load_questions(evaluate.DEFAULT_QUESTIONS)
        self.assertEqual(len(questions), 10)
        self.assertTrue(all(q["expected_answer"] is None and not q["expected_pages"]
                            for q in questions))
        self.assertFalse(questions[-1]["answerable"])

    def test_retrieval_only_never_generates(self):
        document = {"document_filename": "example.pdf", "collection_name": "test-collection"}
        with patch.object(evaluate, "ingest_pdf", return_value=document), \
                patch.object(evaluate, "retrieve_chunks", return_value=[SOURCE]), \
                patch.object(evaluate, "answer_question") as answer, \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate.evaluate_questions("example.pdf", retrieval_only=True)
        answer.assert_not_called()
        self.assertEqual(result["successful_questions"], 10)
        self.assertEqual(result["citation_checks"], 0)
        self.assertEqual(result["abstention_checks"], 0)

    def test_grounded_metrics_and_unanswerable_handling(self):
        questions = [
            {"question": "Energy?", "expected_pages": [2], "answerable": True},
            {"question": "Unknown?", "expected_pages": [], "answerable": False},
        ]
        document = {"document_filename": "example.pdf", "collection_name": "test-collection"}
        with patch.object(evaluate, "load_questions", return_value=questions), \
                patch.object(evaluate, "ingest_pdf", return_value=document), \
                patch.object(evaluate, "retrieve_chunks", return_value=[SOURCE]), \
                patch.object(evaluate, "answer_question", side_effect=[
                    chat.ChatResult("Solar (Page 2)."), chat.ChatResult(chat.NO_ANSWER)]), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate.evaluate_questions("example.pdf")
        self.assertEqual(result["citation_valid"], 2)
        self.assertEqual(result["expected_page_hits"], 1)
        self.assertEqual(result["abstention_hits"], 1)
        self.assertEqual(result["failed_questions"], 0)

    def test_malformed_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            for value in [[], {}, [{"question": ""}], [{"question": "Test", "expected_pages": [-1]}]]:
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    evaluate.load_questions(path)


if __name__ == "__main__":
    unittest.main()