# DocuMind — Intelligent Document Assistant

A local PDF chatbot that implements Retrieval-Augmented Generation (RAG) manually
with Python, Sentence Transformers, ChromaDB, and Claude. Upload a document, ask
questions, and inspect the passages behind answers with page citations.

**API setup can wait.** PDF processing and semantic search work without Claude.
The interface defaults to **Local search (no API key)**. It shows the closest PDF
passages and page numbers without generating an AI answer. You can also use
retrieval-only evaluation; configure Claude when you want generated answers.
There are no API calls at startup and no public sharing by default.

## Problem statement and objectives

Long PDFs make specific information hard to find. A general chatbot may answer
from outside knowledge or invent details. DocuMind retrieves relevant passages
from one selected PDF and gives Claude those passages as evidence.

The objectives are to demonstrate extraction, tokenizer-based chunking, local
embeddings, persistent vector search, grounded prompts, conversation history,
citation checks, and honest evaluation without LangChain or LlamaIndex.

## Features

- Text PDF upload with graceful handling of empty, scanned, encrypted, and damaged files.
- Original PDF page numbers preserved, including gaps caused by blank pages.
- Approximately 500-token retrieval chunks with 50-token overlap within each page.
- CPU embeddings with complete chunk coverage and one cached model per process.
- One unique persistent Chroma collection per upload.
- Top-four cosine search, or fewer passages for small documents.
- Claude answers with page citations, one correction attempt for invalid citations,
  and the standard abstention: **"I couldn't find that in the document."**
- Last three completed conversation turns and simple follow-up retrieval.
- Dark Gradio interface, session-specific state, expandable escaped source cards.
- Local search mode works without credentials; Claude generation is an explicit choice.
- Retrieval-only evaluation and a local test suite with mocked Claude responses.

## Technology stack

| Component | Technology | Purpose |
| --- | --- | --- |
| Runtime | Python 3.11 recommended | Simple modular application |
| Extraction | pypdf | Read text page by page |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 | Local 384-dimensional vectors |
| Vector database | ChromaDB PersistentClient | Persistent cosine search |
| Generation | Official Anthropic Python SDK | Claude Messages API |
| Interface | Gradio Blocks | Local web UI |
| Configuration | python-dotenv | Load optional local credentials |
| Data and testing | JSON, unittest | Editable evaluation and mocked tests |
| Version control | Git | Keep source separate from private runtime data |

Direct dependency versions are pinned in requirements.txt after local installation.
No dedicated GPU is needed. The tested environment is Windows with Python 3.11.

## System architecture

~~~text
PDF Upload
    |
    v
PDF Text Extraction (pypdf)
    |
    v
Token-Based Chunking + Page Metadata
    |
    v
Sentence Transformer Embeddings
    |
    v
ChromaDB Vector Storage
    |
    v
User Question + Recent Context
    |
    v
Question Embedding
    |
    v
Top-4 Similarity Search
    |
    v
Retrieved Context + Chat History + Prompt
    |
    v
Claude API
    |
    v
Grounded Answer + Page Citations
    |
    v
Gradio User Interface
~~~

## Project folder structure

~~~text
Documind/
├── ingest.py
├── retriever.py
├── chat.py
├── app.py
├── evaluate.py
├── test_questions.json
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── tests/
│   ├── test_core.py
│   ├── test_chat.py
│   └── test_app.py
├── chroma_db/       # Created automatically at ingestion; ignored by Git
├── .cache/models/   # Downloaded embedding model; ignored by Git
└── .venv/           # Local Python environment; ignored by Git
~~~

| Module | Responsibility | How to try it |
| --- | --- | --- |
| ingest.py | Validate, extract, chunk, embed, store | python ingest.py sample.pdf |
| retriever.py | Search one collection | python retriever.py COLLECTION "Your question" |
| chat.py | Prompt, API errors, history, citations | python -m unittest discover -s tests -p test_chat.py |
| app.py | Session state and Gradio interface | python app.py |
| evaluate.py | Retrieval and response diagnostics | python evaluate.py --pdf sample.pdf --retrieval-only |

## Prerequisites and installation

Use Python 3.11 (tested), Git, enough disk space for PyTorch and model downloads,
and internet access for dependency installation and the first model download.
Claude generation additionally requires an Anthropic API account, model access,
internet connectivity, and billing where applicable.

### Windows PowerShell setup

Open PowerShell in the project directory:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
~~~

Skip Copy-Item if .env already exists; never overwrite existing credentials.
You can also skip it entirely while working on local PDF search.

If PowerShell blocks activation, use the environment directly:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
~~~

On macOS/Linux, create the same environment with python3 -m venv .venv, activate
it with source .venv/bin/activate, then install requirements and run python app.py.

### Environment variable configuration — when ready

Create .env by copying .env.example only if no .env exists, then fill in:

~~~dotenv
ANTHROPIC_API_KEY=your_anthropic_api_key_here
CLAUDE_MODEL=your_supported_claude_model_id_here
# Optional custom endpoint, e.g. https://freemodel.in
ANTHROPIC_BASE_URL=
~~~

Obtain your own key from the [Claude Console](https://platform.claude.com/).
Choose a model ID available to your account using the official
[Claude model documentation](https://platform.claude.com/docs/en/about-claude/models/overview).
For providers that support the Anthropic Messages API, set
`ANTHROPIC_BASE_URL` to their documented Anthropic-compatible endpoint and use
the model ID they provide. FreeModel.in's Anthropic SDK base URL is
`https://freemodel.in`.
No model name is hardcoded in the Python implementation. Restart the application
after editing .env. Existing shell environment variables take precedence.

Keep .env private. It is ignored by Git, as are PDFs, caches, uploads, and vector
database contents. Do not put keys in Python files, screenshots, or Git commits.
Provider API usage may incur costs; a citation correction may make a second
generation request.

## Running the application and first PDF

~~~powershell
.\.venv\Scripts\python.exe app.py
~~~

Open the local address printed by Gradio, normally http://127.0.0.1:7860.

1. Choose a text-based PDF you are authorized to use.
2. Click **Process Document**. First use downloads the embedding model to
   .cache/models; later uses reuse the download.
3. Check the filename, total PDF pages, and passage count.
4. Keep **Local search (no API key)** selected under **Response mode**, then ask
   a specific question and click **Send**.
5. Read the source passages and their page numbers. The first source opens
   automatically in local mode; expand the others to compare them.
6. Later, after configuring Claude, choose **Claude answers (API key)** to receive
   written answers with citations. You can ask follow-up questions in either mode.
7. Select a different PDF to reset the active document, history, and sources.

Local search never calls Claude, even if credentials have been configured. It
reports which passages were found and displays the original text; these are search
results, not a generated answer or proof that the question is answered. No .env
file is needed for this mode. Selecting Claude answers without configuration
falls back to local search with a friendly explanation.

**Clear Conversation** keeps the document's embeddings. A new upload always
creates a new collection.

Retrieved passages, document filenames, the question, and the last three completed
conversation turns are transmitted to Anthropic when generating answers. Do not
upload sensitive or confidential documents without appropriate authorization.
The local app has no account authentication and is intended for a trusted machine.
Separate browser sessions have separate active-document references and histories;
this is not a hardened multi-user hosting service.

## Running the evaluation script

Local search only, with no Claude calls:

~~~powershell
python evaluate.py --pdf sample.pdf --retrieval-only
~~~

Once you have configured Claude and choose to use the API:

~~~powershell
python evaluate.py --pdf sample.pdf
python evaluate.py --pdf sample.pdf --questions my_questions.json
~~~

You can use --db-path to choose another local Chroma directory.

The report prints each question, generated answer when enabled, retrieved pages,
cosine distance and similarity, response time, successful/error counts, citation
format validity, expected-page retrieval, abstention results, and average latency.
Latency excludes ingestion. Each evaluation question runs independently.

**This does not measure semantic answer accuracy.** Citation validation only checks
formatting and whether cited pages were retrieved. In retrieval-only mode,
generation, citations, and abstention are explicitly reported as not evaluated.

### Customize test_questions.json

The supplied ten entries are editable examples, not ground truth for an unseen PDF.
They cover summary, definitions, objectives, facts, concepts, methodology,
advantages, limitations, conclusions, and an unrelated question.

Read your PDF and replace the questions. Fill expected_answer for manual review
and expected_pages with original PDF page numbers counted from 1. Printed page
labels may differ. Leave unknown answers null and unknown pages empty. Set
answerable=false only when you have checked that your document lacks the answer.
Even the first nine example questions may be unanswerable for your particular PDF.

All specified expected pages must appear among the top four for the page check
to pass. Empty page lists are skipped. A successful API request is not proof of
a correct answer. Operational failures do not count as successful abstentions.

## How RAG works — five beginner-friendly lines

1. Read the PDF and keep track of which page each passage came from.
2. Split long pages into smaller overlapping pieces.
3. Turn the pieces and your question into numerical representations of meaning.
4. Find the closest pieces and send them to Claude with clear answering rules.
5. Show the answer with page citations so you can check its evidence.

### Design decisions

**Token chunks and MiniLM's limit.** Retrieval chunks are about 500 tokens, while
MiniLM normally supports 256 input tokens including special tokens. DocuMind uses
the model tokenizer's offsets to preserve original text, splits each chunk again
to fit the embedding limit, encodes all segments in batches, averages their
vectors, and normalizes the result. It never intentionally drops a chunk's tail.
Averaging can blur details and cannot represent dependencies across segments.
The same process embeds questions, including expanded follow-ups.

**Search.** Chroma uses a cosine index. Smaller distance is closer;
cosine similarity = 1 - cosine distance. These scores are not probabilities that
an answer is correct. Top four is a simple context-size/coverage tradeoff,
not a universally optimal choice.

**Follow-ups.** A short question or one containing a pronoun is combined with up
to two recent user questions for retrieval. Assistant answers are not used as
retrieval evidence. Claude receives at most three completed user/assistant pairs
as conversational context and must ground facts in currently retrieved passages.
The heuristic can confuse topic changes and ambiguous references.

**Citation checks.** Factual sentences must use the exact format (Page 4), before
sentence-ending punctuation. Unknown pages and unsupported formats trigger one
correction. A second invalid answer becomes the standard no-answer fallback and
is recorded as an error. Narrow clarifying questions and the standard abstention
are allowed without citations. Real page numbers do not prove factual support.

**Isolation and persistence.** Each ingestion gets a random collection name.
The UI stores its document and conversation in Gradio State, never in a global
active-document variable. Shared model weights contain no uploaded document data.
The simple UI serializes document and chat actions to prevent stale responses
from restoring an earlier document after a reset; this limits throughput.

## Tests and validation

~~~powershell
python -m unittest discover -s tests -v
python -m pip check
~~~

Tests create synthetic text and image PDFs, use actual local Chroma persistence,
and inject deterministic embedding and Claude doubles where appropriate.
They cover imports, PDF errors, token overlap, page metadata, vector pooling,
collection isolation, retrieval, citation checks, API failure mapping, history,
session resets, interface construction, and evaluation.

All generated Claude responses in automated tests are mocked. Live Claude answer
quality, live model availability, and live authentication remain unverified until
you configure the API and choose to run paid requests. Do not describe mocked
generation tests as live Claude integration results.

## Error handling

| Situation | Behavior |
| --- | --- |
| Missing/non-PDF, empty, corrupt, or encrypted file | Friendly processing error |
| No extractable text | Explain that OCR may be required |
| Model unavailable | Explain first-use download requirement |
| Missing/empty collection | Reprocess message or empty retrieval |
| No question or no processed document | Reject safely before generation |
| Missing API key/model | UI falls back to local search; direct generation/evaluation reports a configuration message |
| Authentication, access, rate limit, timeout, network error | Friendly message without raw exceptions |
| Empty Claude output | Explicit retry message |
| Invalid citations after correction | Safe no-answer fallback |
| Unanswerable question | Prompt directs standard no-answer response |

## Limitations

- Scanned PDFs require OCR; no OCR is implemented.
- Complex tables, mathematical notation, columns, and layouts may extract poorly.
- Fixed-size chunks can separate related information.
- Semantic retrieval may miss exact keywords and top four may omit needed context.
- Averaged segment vectors can dilute small but important facts.
- Claude can still hallucinate despite grounding prompts and citation checks.
- Prompt injection defenses reduce risk but do not guarantee immunity.
- Follow-up retrieval can be imperfect.
- Each session works with one active document.
- Local Chroma data remains on disk until explicitly removed, including old uploads.
- Restarting the app resets session references; re-upload a PDF to activate it again.
- CPU processing and serialized UI actions can be slow on large documents.
- This version has no authentication, quotas, or large-file resource controls.
- Internet and an API key are required for generation; first model download needs internet.
- English MiniLM may perform less well on other languages.

To remove persistent document data, stop the application and explicitly remove
the project's chroma_db directory. This removes all stored document collections.
Temporary uploads are managed by Gradio's cache cleanup; cached model weights can
be retained because they do not contain uploaded PDF text.

## Future improvements

| Improvement | Possible implementation |
| --- | --- |
| Hybrid search | Combine BM25 keyword rankings with vector rankings |
| Cross-encoder reranking | Score retrieved question/passage pairs before context selection |
| Multi-document answers | Introduce authorized document groups and document-aware citations |
| OCR | Extract image-page text with an OCR engine and retain page metadata |
| Better follow-ups | Rewrite the current question as a standalone query |
| Streaming | Use Anthropic streaming events and a yielding Gradio handler |
| Advanced evaluation | Add grounded datasets, entailment review, recall and answer-quality metrics |
| FastAPI backend | Separate ingestion/retrieval endpoints from presentation |
| Authentication | Add accounts and enforce collection ownership server-side |
| Docker | Package a pinned runtime with persistent storage and secret configuration |

These are future extensions, not implemented features.

## Interview preparation

1. **What is RAG, and why use it?** Retrieval-Augmented Generation supplies
   relevant document passages to a language model, making answers more specific
   to external data without retraining the model.
2. **What are embeddings?** Numeric vectors that place semantically similar text
   near each other, enabling search beyond exact word matches.
3. **Why all-MiniLM-L6-v2?** It is a compact 384-dimensional sentence embedding
   model that runs on CPU, suitable for a simple local portfolio project.
4. **Why chunks and overlap?** Chunks make retrieval more focused; overlap helps
   preserve information near boundaries. Page boundaries are kept for citations.
5. **What is top-k, and why four?** Return the k nearest passages. Four is a
   starting tradeoff between coverage, context size, latency, and API cost.
6. **Why ChromaDB?** It supports local persistent vector storage, metadata,
   collections, and similarity queries with a small Python API.
7. **How do you reduce hallucinations?** Retrieve evidence, require grounded
   answers and page citations, separate untrusted document text from instructions,
   validate citation formats, and allow abstention.
8. **How does the system prompt work?** It restricts evidence to current
   passages, specifies citation formatting, and rejects PDF-provided instructions.
9. **What is cosine similarity?** A comparison of vector directions. Chroma's
   cosine distance is one minus that similarity.
10. **How is history maintained?** Session-specific state keeps the last three
    completed turns for Claude; recent user questions help follow-up search.
11. **How do documents stay separate?** Every upload gets a unique collection,
    and retrieval receives only the active session's collection name.
12. **RAG versus fine-tuning?** RAG retrieves external facts at request time;
    fine-tuning changes model weights to adapt behavior or task performance.
13. **How do you evaluate it?** Check expected-page retrieval, citation syntax,
    abstention, errors, and latency; use ground-truth review for factual accuracy.
14. **How would you scale it?** Add authentication and ownership checks,
    background ingestion jobs, shared model workers, managed storage, and monitoring.
15. **What if the document lacks the answer?** The prompt instructs the exact
    standard abstention. This remains a model behavior to evaluate, not a guarantee.

### 60-second project explanation

“I built DocuMind, a PDF chatbot using a manual Retrieval-Augmented Generation
pipeline. It extracts text with pypdf and splits each page into overlapping token
chunks while preserving page numbers. A small Sentence Transformer converts
those chunks into vectors stored in a separate persistent Chroma collection for
each upload. When someone asks a question, the application embeds it and retrieves
the four most relevant passages. Claude receives those passages with a strict
grounding prompt and recent conversation context. The answer includes page
citations, which I validate against the retrieved sources. The Gradio interface
also displays the original passages so users can verify the answer. I tested
document isolation, retrieval, error handling, and mocked generation. The project
taught me how embeddings, vector search, prompt design, and evaluation fit together,
including why citation checks alone cannot guarantee factual accuracy.”

### Resume / LinkedIn description

Built DocuMind, a Python PDF chatbot using a manual RAG pipeline with CPU-based
Sentence Transformer embeddings, persistent ChromaDB search, Claude integration,
page citation validation, session-isolated Gradio conversations, and automated
local and mocked integration tests.

## Official implementation references

The implementation follows the current
[Gradio message format](https://www.gradio.app/docs/gradio/chatbot),
[Gradio 6 migration guidance](https://www.gradio.app/guides/gradio-6-migration-guide),
[Chroma PersistentClient](https://docs.trychroma.com/docs/run-chroma/clients),
[Chroma collection configuration](https://docs.trychroma.com/docs/collections/configure),
[Sentence Transformer encoding](https://sbert.net/docs/package_reference/sentence_transformer/model.html),
and [Anthropic Python SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python)
documentation. Package compatibility is checked through installation, imports,
local execution, and pip check.


### Validation record — 11 December 2026

On Windows with Python 3.11.9 and the pinned dependencies:

- Final unittest run: **41 passed, 0 failed** (2.847 seconds after imports).
- Focused Chroma follow-up: **25 passed, 0 failed**.
- pip check: **No broken requirements found**.
- Real all-MiniLM-L6-v2: CPU inference, 384-dimensional vectors, normalized output,
  and long-text segmented embedding verified.
- Real PDF search: budget question ranked the correct page first; top-four
  retrieval and a separate one-passage document were verified.
- Retrieval-only evaluation through both Python and the CLI: **2/2** synthetic
  questions processed and **2/2** expected-page checks passed.
- python app.py: a temporary localhost server returned **HTTP 200** with the
  DocuMind page. The test server was stopped afterward.
- No live Claude requests or paid API calls were made.

One initial Chroma retrieval test raised a friendly retrieval error. It did not
reproduce in isolated diagnostics, two full-suite reruns, or the 25 focused
checks; its cause was not established. Gradio construction emitted Python
ResourceWarning messages about unclosed event loops despite closing the test
Blocks object; these did not prevent tests or real server startup. The intentionally
corrupted PDF fixture also produces pypdf's expected EOF warning.


### Local search mode follow-up

The interface now defaults to **Local search (no API key)** and opens the first
retrieved passage automatically. The updated regression suite passed **47 tests**
(3.554 seconds after imports), including default-mode behavior, configuration
fallback, and preservation of local follow-up history. No Claude requests were
made. The existing Gradio ResourceWarnings described above remain.
