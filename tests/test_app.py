"""Session isolation, local search, and Gradio construction without API calls."""
import os
import unittest
from unittest.mock import patch

import app
from chat import ChatResult, NO_ANSWER

DOC = {"collection_name": "doc_one", "document_filename": "one.pdf",
       "num_pages": 3, "num_chunks": 4}
SOURCE = {"text": "<script>alert(1)</script>", "page_number": 2,
          "document_filename": "one.pdf", "similarity": 0.8, "distance": 0.2}


class AppTests(unittest.TestCase):
    def test_independent_session_containers(self):
        first, second = app.new_session(DOC), app.new_session()
        first["history"].append({"role": "user", "content": "Hello"})
        self.assertEqual(second["history"], [])
        self.assertEqual(second["document"], {})

    def test_selecting_document_resets_everything(self):
        state, messages, sources, info, status, question = app.select_document("new.pdf")
        self.assertEqual(state["document"], {})
        self.assertEqual(state["history"], [])
        self.assertEqual(messages, [])
        self.assertEqual(sources, app.EMPTY_SOURCES)

    def test_processing_replaces_document(self):
        with patch("app.ingest_pdf", return_value=DOC):
            result = app.process_document("one.pdf", progress=lambda *a, **k: None)
        self.assertEqual(result[0]["document"], DOC)
        self.assertEqual(result[0]["history"], [])
        self.assertEqual(result[1], [])

    def test_failed_processing_leaves_no_active_document(self):
        with patch("app.ingest_pdf", side_effect=app.IngestionError("No extractable text")):
            result = app.process_document("bad.pdf", progress=lambda *a, **k: None)
        self.assertEqual(result[0]["document"], {})
        self.assertIn("No extractable text", result[4])

    def test_clear_keeps_document_embeddings(self):
        state = app.new_session(DOC)
        state["history"] = [{"role": "user", "content": "old"}]
        result = app.clear_conversation(state)
        self.assertEqual(result[0]["document"], DOC)
        self.assertEqual(result[0]["history"], [])

    def test_empty_or_unprocessed_question_never_calls_retrieval(self):
        with patch("app.retrieve_chunks") as retrieve:
            app.respond("", app.new_session(DOC))
            app.respond("What is the topic?", app.new_session())
        retrieve.assert_not_called()

    def test_question_uses_only_session_collection(self):
        with patch("app.retrieve_chunks", return_value=[SOURCE]) as retrieve, \
                patch("app.is_claude_configured", return_value=True), \
                patch("app.answer_question", return_value=ChatResult("A fact (Page 2).")):
            result = app.respond(
                "Tell me the main findings", app.new_session(DOC), app.CLAUDE_MODE
            )
        self.assertEqual(retrieve.call_args.args[1], "doc_one")
        self.assertEqual(len(result[0]["history"]), 2)
        self.assertIn("&lt;script&gt;", result[2])
        self.assertNotIn("<script>", result[2])

    def test_errors_are_visible_but_excluded_from_model_history(self):
        with patch("app.retrieve_chunks", return_value=[SOURCE]), \
                patch("app.is_claude_configured", return_value=True), \
                patch("app.answer_question", return_value=ChatResult(
                    "Connection error", error=True
                )):
            result = app.respond("Question", app.new_session(DOC), app.CLAUDE_MODE)
        self.assertEqual(result[0]["history"], [])
        self.assertEqual(len(result[1]), 2)
        self.assertEqual(result[1][-1]["content"], "Connection error")

    def test_default_local_mode_works_without_credentials(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("app.retrieve_chunks", return_value=[SOURCE]), \
                patch("app.answer_question") as generate:
            result = app.respond("Who is the author?", app.new_session(DOC))
        generate.assert_not_called()
        self.assertNotIn("Configuration error", result[1][-1]["content"])
        self.assertNotIn("CLAUDE_MODEL", result[1][-1]["content"])
        self.assertIn("Page 2", result[1][-1]["content"])
        self.assertEqual(len(result[0]["history"]), 2)
        self.assertIn("&lt;script&gt;", result[2])
        self.assertNotIn("<script>", result[2])
        self.assertRegex(result[2], r"<details\b[^>]*\bopen(?:\s|>)")

    def test_local_mode_never_generates_even_when_claude_is_configured(self):
        with patch("app.is_claude_configured", return_value=True), \
                patch("app.retrieve_chunks", return_value=[SOURCE]), \
                patch("app.answer_question") as generate:
            app.respond("Question", app.new_session(DOC), app.LOCAL_MODE)
        generate.assert_not_called()

    def test_unconfigured_claude_selection_falls_back_to_local_search(self):
        with patch("app.is_claude_configured", return_value=False), \
                patch("app.retrieve_chunks", return_value=[SOURCE]), \
                patch("app.answer_question") as generate:
            result = app.respond("Question", app.new_session(DOC), app.CLAUDE_MODE)
        generate.assert_not_called()
        self.assertNotIn("Configuration error", result[1][-1]["content"])
        self.assertIn("Page 2", result[1][-1]["content"])
        self.assertIn("&lt;script&gt;", result[2])

    def test_local_search_with_no_passages_abstains_without_generating(self):
        with patch("app.retrieve_chunks", return_value=[]), \
                patch("app.answer_question") as generate:
            result = app.respond("Question", app.new_session(DOC))
        generate.assert_not_called()
        self.assertEqual(result[1][-1]["content"], NO_ANSWER)
        self.assertEqual(result[2], app.EMPTY_SOURCES)

    def test_local_follow_up_uses_previous_user_question(self):
        with patch("app.retrieve_chunks", return_value=[SOURCE]) as retrieve, \
                patch("app.answer_question") as generate:
            first = app.respond("Explain the water recycling project", app.new_session(DOC))
            second = app.respond("What are its limitations?", first[0])
        generate.assert_not_called()
        query = retrieve.call_args.args[0]
        self.assertIn("Explain the water recycling project", query)
        self.assertIn("What are its limitations?", query)
        self.assertEqual(len(second[0]["history"]), 4)

    def test_claude_configuration_rejects_missing_and_template_values(self):
        valid = {"ANTHROPIC_API_KEY": "test-key", "CLAUDE_MODEL": "test-model"}
        invalid = [
            {},
            {"ANTHROPIC_API_KEY": "test-key"},
            {"CLAUDE_MODEL": "test-model"},
            dict(valid, ANTHROPIC_API_KEY="your_anthropic_api_key_here"),
            dict(valid, CLAUDE_MODEL="your_supported_claude_model_id_here"),
        ]
        for environment in invalid:
            with self.subTest(environment=environment), \
                    patch.dict(os.environ, environment, clear=True):
                self.assertFalse(app.is_claude_configured())
        with patch.dict(os.environ, valid, clear=True):
            self.assertTrue(app.is_claude_configured())

    def test_gradio_application_constructs(self):
        demo = app.create_app()
        self.addCleanup(demo.close)
        self.assertTrue(demo.blocks)
        self.assertEqual(demo.analytics_enabled, False)
        mode_controls = [component for component in demo.blocks.values()
                         if getattr(component, "label", None) == "Response mode"]
        self.assertEqual(len(mode_controls), 1)
        self.assertEqual(mode_controls[0].value, app.LOCAL_MODE)


if __name__ == "__main__":
    unittest.main()
