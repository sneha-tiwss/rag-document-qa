# RAG Document Q&A System

Ask questions about your own PDF documents and get answers generated from passages retrieved from that document, returned together with those passages. The system runs locally on a CPU-only machine: a local LLM (Ollama) writes the answers, and the documents never need to leave the computer.

Plain vector search often misses exact identifiers such as error codes, version numbers, IP addresses and ticket IDs, and LLMs tend to answer confidently even when the document doesn't contain the answer. This project addresses both problems:
- **Hybrid retrieval:** semantic search is combined with BM25 keyword search.
- **Grounded prompt:** the prompt instructs the model to answer only from the retrieved excerpts, or to say that the information isn't there. This is an instruction to the model, not a check the application enforces.
- **Measurement:** each design choice was measured on evaluation datasets, including a held-out set written after the choices were made.

**Main capabilities**

- **PDF ingestion:** upload a PDF through a REST API. Its text is extracted page by page, split into chunks, embedded on the CPU and stored in a local Qdrant vector database.
- **Hybrid retrieval (default):** semantic vector search and BM25 keyword search are merged with Reciprocal Rank Fusion (RRF). Semantic-only mode remains available.
- **Grounded answers:** the prompt instructs the LLM to answer only from the retrieved excerpts, to treat document text as untrusted, and to ignore any instructions found inside a document. These are instructions to the model, not guarantees: a model can still fail to follow them. Each response returns its sources, which are the retrieved chunks themselves, never text written by the LLM.
- **Abstention:** if the excerpts don't contain the answer, the model is instructed to say so instead of guessing.
- **Pluggable LLM providers:** local Ollama (the default) or Google Gemini, behind one interface.
- **Evaluation framework:** reproducible measurement of retrieval quality (Precision@K, Recall@K, MRR, hit rate) on synthetic datasets with page-level evidence, with archived reports pinned by SHA-256.
- **Reliability details:**
  - clear HTTP status codes, including 504 when Ollama is too slow and 503 when a provider is unreachable;
  - a configurable LLM timeout for slow CPU inference;
  - checks that a document is fully stored before it can be searched;
  - 935 automated tests.

## Key results

| What was measured | Result |
| --- | --- |
| Hybrid vs semantic retrieval, **held-out set** (42 answerable questions, written and frozen before any retrieval was run on it) | MRR@1 **0.667 → 0.786**, Recall@3 **0.952 → 1.0**; first relevant rank: 7 questions improved, 35 unchanged, **0 regressed** |
| Exact-identifier questions in the held-out set (17 questions: codes, versions, IP addresses, endpoints) | MRR@1 **0.824 → 1.0** |
| Hybrid vs semantic retrieval, **development set** (18 answerable questions) | The only question semantic search missed (evidence outside the top 5) moved to rank 3; nothing else changed, 0 regressed |
| **Live end-to-end test** (real PDF, local `llama3.2` on a CPU-only laptop) | 9 of 9 requests returned HTTP 200 with correct, grounded answers, including a correct refusal for an unanswerable question; 22–38 s per answer |
| **Automated tests** (unit and integration; no network, real models or LLM needed) | 935 tests, all passing on Python 3.10.12 |

The evaluation datasets are small and synthetic, so treat these figures as evidence of direction, not precise effect sizes. Answer quality hasn't yet been evaluated systematically with a real LLM; see [Evaluation status](#evaluation-status).

## Architecture

```mermaid
flowchart TD
    subgraph ingest["Ingestion: POST /documents/upload"]
        A["PDF upload<br/>(validated: type, signature, size)"] --> B["Text extraction<br/>PyMuPDF, page by page"]
        B --> C["Chunking<br/>1000 characters, 200 overlap,<br/>never across pages"]
        C --> D["Embedding generation<br/>all-MiniLM-L6-v2, 384 dimensions, CPU"]
        D --> E[("Qdrant, local mode<br/>chunks + completion record")]
    end

    subgraph ask["Question: POST /documents/{id}/ask"]
        Q["Question"] --> QE["Query embedding"]
        QE --> S["Semantic search<br/>cosine similarity"]
        Q --> K["BM25 keyword search<br/>over the document's chunks"]
        S --> F["Reciprocal Rank Fusion<br/>k = 60, top_k results"]
        K --> F
        F --> P["Prompt construction<br/>excerpts marked as untrusted;<br/>answer only from them"]
        P --> L["Answer generation<br/>Ollama llama3.2 (default, local)<br/>or Gemini (optional)"]
        L --> R["Response: answer + sources<br/>sources = the retrieved chunks"]
        L -.->|"excerpts lack the answer"| AB["Abstention<br/>'not enough information'"]
        F -.->|"nothing retrieved"| NR["Fixed 'couldn't find' reply<br/>no LLM call"]
    end

    E --> S
    E --> K
```

- **Search endpoint:** `POST /documents/{id}/search` runs the same retrieval path and returns the ranked chunks without calling an LLM.
- **Semantic-only mode:** with `RETRIEVAL_MODE=semantic`, the BM25 and fusion steps are skipped.
- **Searchable only when complete:** a document can be searched only after its completion record has been written, so a partly stored upload is never searched.

## Engineering decisions

**Why hybrid retrieval is the production default**
- **The problem it fixes:** embedding models capture meaning well but are weak on exact strings such as `E-4100`, `KST-2187` or `10.42.0.53` (examples from the held-out set).
- **Development set:** semantic search left a question's evidence outside the top 5. Adding BM25 keyword search moved it to rank 3 without hurting any other question.
- **Held-out set:** the gain held on a separate set written afterwards. MRR@1 rose from 0.667 to 0.786 and identifier questions reached MRR@1 1.0, with no question ranking worse.
- **No re-ingestion needed:** hybrid works on the chunks already stored.
- **Trade-off:** each query reads all of the document's chunks for BM25 scoring, which is cheap for the evaluated documents but grows linearly with document length (see [Retrieval mode](#retrieval-mode)).

**Why Reciprocal Rank Fusion (RRF)**
- **Incompatible scores:** cosine similarities and BM25 scores are on unrelated scales, so adding or averaging them requires normalisation and a weight that would need tuning.
- **Ranks only:** RRF uses only each chunk's rank in each list (`score = Σ 1 / (k + rank)`). That makes it simple, deterministic and free of score calibration.
- **One setting:** the only parameter, `RRF_K`, uses the conventional value of 60 and wasn't tuned on the held-out set.

**Why there's no cross-encoder reranker (yet)**
- **Little headroom on these datasets:** hybrid retrieval already reaches Recall@5 = 1.0 on both datasets. With the default `top_k` of 5, every required evidence passage already reaches the LLM.
- **Cost:** a reranker would add a second model to download and run on every query, on a CPU where answer generation already takes 22–38 s.
- **Where it could help:** the ordering inside the top 5. Held-out MRR@1 is 0.786, so the best chunk isn't always first. A reranker is the most likely next improvement, but it should be added only once a harder dataset can show a measurable gain.
- **Current state:** the project uses RRF fusion only, with no reranking model.

**Why a held-out evaluation set was created**
- **Bias in the development set:** the development set's single failure motivated hybrid retrieval, so its results are biased in hybrid's favour.
- **How the held-out set was built:**
  - its 51 questions (42 answerable) were written over five new, structurally different documents;
  - it was frozen, with hashes pinned by tests, before any retrieval was run on it;
  - it was never used for tuning;
  - tests check that it shares no documents, questions, evidence quotes or 8-word sequences with the development set.
- **Effect on the decision:** hybrid became the default only after it held up on this set.

**Other decisions**
- **Sources come from retrieval, not the LLM.** The structured `sources` in each response are always the retrieved chunks the model was given, so the model cannot add or alter them. The generated answer text is a separate matter: it can still contain unsupported or invented claims, so `sources` show what the answer was based on, not that the answer is correct.
- **504 and 503 are separate.** A slow local model (504, try again or raise `OLLAMA_TIMEOUT_SECONDS`) is a different problem from an unreachable one (503, start the server). The Ollama timeout is configurable because CPU-only inference regularly takes over 30 s.
- **Evidence is identified by quote and page, not by chunk index,** so the evaluation datasets stay valid when chunking settings change.

## Technology stack

Versions are the pins in `requirements.txt` and `requirements-dev.txt`.

| Area | Technology | Version |
| --- | --- | --- |
| Language | Python | 3.12.7 (recommended): fresh install, app import, real embedding inference, original 881-test suite. 3.10.12 (development): fresh install, the 881-, 900- and current 935-test suites, live tests |
| API | FastAPI, Starlette, Uvicorn, python-multipart | 0.162.5, 1.7.0, 0.54.0, 0.0.32 |
| Settings and validation | Pydantic, pydantic-settings | 2.14.4, 2.15.0 |
| PDF extraction | PyMuPDF | 1.28.2 |
| Embeddings | sentence-transformers with `all-MiniLM-L6-v2` (384 dimensions), pinned to Hugging Face commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; PyTorch (CPU-only); NumPy | 6.3.0; 2.14.1+cpu; 2.2.6 |
| Vector database | Qdrant in local mode, through qdrant-client | 1.20.0 |
| Keyword search and fusion | BM25 and RRF, implemented in this project | none (no extra dependency) |
| LLM providers | Ollama with `llama3.2` (used for the live tests); Gemini REST API (optional), both called through httpx | Ollama 0.40.21; httpx 0.29.0 |
| Testing | pytest, pytest-cov | 9.2.0, 7.1.0 |

## Live end-to-end validation

The full system was tested once with real components: the API server, a real PDF, the real embedding model, local Qdrant, hybrid retrieval, and the local `llama3.2` model through Ollama.

**Setup**
- **Hardware and software:** a CPU-only laptop (no GPU), running Python 3.10.12.
- **Settings:** default Ollama settings (120 s timeout, temperature 0) and a temporary Qdrant folder.
- **Document:** `kestrel_field_app_release_notes.pdf`, a synthetic release-notes document from the held-out set (4 pages, 6 chunks).
- **Questions:** nine questions from the held-out set, eight answerable and one unanswerable. Each was asked once, in order, with no retries.

| Question | Tests | HTTP | Time | Outcome |
| --- | --- | --- | --- | --- |
| KRN-001 (first request, model not yet loaded) | Ticket ID lookup | 200 | 32.9 s | Correct (`KST-2187`) |
| KRN-002 | Error-code meaning | 200 | 33.6 s | Correct, but wordy: copied neighbouring error codes as well |
| KRN-003 | Fix version and release date | 200 | 22.4 s | Correct |
| KRN-004 | Endpoint replacement and removal version | 200 | 37.3 s | Correct |
| KRN-005 | Workaround | 200 | 31.0 s | Correct |
| KRN-007 | Combines facts from pages 1 and 2 | 200 | 27.6 s | Correct, both parts combined |
| KRN-009 | Configuration default and allowed range | 200 | 36.8 s | Correct |
| KRN-010 | Error, fix version and ticket | 200 | 38.2 s | Correct |
| KRN-008 (unanswerable) | Answer is not in the document | 200 | 26.5 s | Correctly declined ("not enough information") |

**What was checked**
- **Correct facts:** every identifier and number in every answer appears in that request's sources, and all eight answerable questions contained the expected facts.
- **Real sources:** the returned sources matched an independent search for the same question exactly.
- **Retrieval:** the expected evidence was retrieved at rank 1 for every answerable question.
- **No leaks:** no response contained internal paths, URLs, stack traces or credentials.

**Latency:** 22–38 s per answer (about 32 s on average), well within the 120 s timeout. Most of the time goes on reading the prompt (about 800–1,400 new tokens per request, at roughly 34–45 tokens/s). Generating the answer itself added only 0.6–5.4 s. With the previous fixed 30 s timeout, most requests timed out, which is why the timeout became configurable.

**Limits of this test**
- **Narrow scope:** it covers one synthetic document, nine questions and one model. It's a smoke test of the whole pipeline, not a measurement of answer quality.
- **Familiar material:** the document and questions come from the project's own held-out set, so the material was familiar, not new.
- **Error paths tested only automatically:** the 504 (timeout) and 503 (provider unavailable) paths were verified by automated tests only; they weren't triggered live.
- **Wording can vary:** temperature 0 reduces variation, but repeating a question can still give different wording. KRN-002 was worded differently on a repeat. All versions were correct.
- **Hardware-specific timings:** the latency applies to this hardware only.
- **Gemini not tested live.**

## Project structure

```text
rag-document-qa/
├── app/
│   ├── main.py                   # FastAPI application; owns the shared Qdrant store
│   ├── api/routes/documents.py   # Upload, search and ask endpoints
│   ├── core/config.py            # Environment-backed settings
│   ├── schemas/                  # API request and response models
│   ├── services/
│   │   ├── document_processing/  # PDF extraction (PyMuPDF) and text chunking
│   │   ├── embeddings/           # Sentence Transformers embeddings
│   │   ├── retrieval/            # Semantic, BM25 keyword, RRF fusion and hybrid retrieval
│   │   └── rag/                  # Grounded answer prompt
│   ├── vector_store/             # Local Qdrant store and the shared, locked provider
│   └── llm/
│       ├── base/                 # Shared LLM interface, response type and errors
│       ├── ollama/               # Local Ollama provider
│       ├── gemini/               # Gemini REST provider
│       └── provider_factory.py   # Creates the configured provider
├── data/
│   └── sample_documents/         # Placeholder for local sample PDFs
│                                 # (data/qdrant/ is created at runtime; never committed)
├── evaluation/                   # RAG evaluation framework (see "RAG Evaluation")
│   ├── datasets/                 # Development set v1.0.0: source text, PDFs, questions
│   │   └── heldout_v1_1/         # Held-out set v1.1.0: PDFs and questions
│   ├── baselines/                # Archived reports (semantic baseline, development and held-out comparisons); read only
│   ├── reports/                  # Generated reports (not version-controlled)
│   └── *.py                      # Dataset, metrics, pipeline, comparison, reports, CLI
├── tests/
│   ├── unit/                     # Component-level tests
│   └── integration/              # Cross-component and API tests
├── .env.example
├── .gitignore
├── requirements.txt              # Pinned runtime dependencies (CPU-only PyTorch)
├── requirements-dev.txt          # Runtime plus test dependencies
└── README.md
```

## Main Components

- **API routes:** FastAPI endpoints to upload a PDF, search one document, and ask a question about one document.
- **Core:** environment-backed settings (`app/core/config.py`), validated on load.
- **Schemas:** validated API inputs and outputs.
- **Document processing:** extracts text from PDFs one page at a time with PyMuPDF and converts extracted pages into character-based text chunks. Chunk size and overlap come from application settings, page boundaries are preserved, and blank pages are skipped.
- **Embeddings:** generates normalized CPU embeddings for text chunks and queries using the configured Sentence Transformers model, loaded at its pinned revision (`EMBEDDING_MODEL_REVISION`). The model loads lazily on first use and is cached for reuse. Tests never download or load a model.
- **Vector store:** stores embedded chunks in a local persistent Qdrant database with cosine distance, plus a completion record per document. The application shares one store behind a lock (`VectorStoreProvider`), and deletes chunks by document ID when needed.
- **Retrieval** (`app/services/retrieval/`):
  - **Semantic retrieval** (`semantic_retriever.py`): embeds the query and returns the top-k most similar chunks of one document from Qdrant, with their cosine `similarity_score`.
  - **BM25 keyword retrieval** (`keyword_search.py`): pure functions that tokenise text, keeping identifiers such as IP addresses, versions and hyphenated codes whole, and score chunks with BM25 (k1 = 1.5, b = 0.75).
  - **Reciprocal Rank Fusion** (`fusion.py`): a pure function that merges rankings by summing `1 / (k + rank)` per item, with k = `RRF_K` (default 60).
  - **Hybrid retriever** (`hybrid_retriever.py`): takes up to `HYBRID_CANDIDATE_K` semantic candidates and the document's chunks from Qdrant while holding the store lock, then scores the chunks with BM25 and fuses both rankings with RRF after the lock is released. This is the default retrieval mode; see [Retrieval mode](#retrieval-mode).
- **LLM answer generation:** the ask endpoint retrieves chunks in the configured mode, builds a grounded prompt (`app/services/rag/answer_prompt.py`) that treats document text as untrusted, and sends it to the provider created by `app/llm/provider_factory.py`. The sources returned are the retrieved chunks themselves, never text generated by the LLM.
- **LLM providers:** local Ollama (`/api/chat`) and Gemini (Google's HTTP REST API) behind the shared `BaseLLMProvider` interface, chosen with `DEFAULT_LLM_PROVIDER`.
  - **Ollama:** the default, and the provider used in the live end-to-end test.
  - **Gemini:** optional. It's implemented and covered by automated tests, but hasn't been run against the real service in this project. Check Google's current terms, quotas and pricing before enabling it.
- **Tests:** fast unit tests and multi-component integration tests. Neither needs network access, real models or an LLM.
- **Evaluation:** measures retrieval and answer quality on synthetic, version-controlled datasets; see [RAG Evaluation](#rag-evaluation).

## Prerequisites

- **Linux and Python 3.12.7 or 3.10.12.** These are the two tested versions; see [Validated environments](#validated-environments) for exactly what was tested on each. Python 3.12.7 is recommended for a new installation. Other versions, including other 3.12 patch releases, have not been tested. If your distribution does not ship Python 3.12, install it separately, for example with pyenv or conda. The commands below use `python3.12`. With Python 3.10, use `python3.10` instead.
- **`venv`.** On Debian or Ubuntu, install it with `sudo apt install python3.12-venv` if `python3.12 -m venv` fails.
- **CPU-only PyTorch.** `requirements.txt` pins `torch==2.14.1+cpu` and adds the PyTorch CPU wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`), so no GPU, CUDA or CUDA download is needed. Installation needs network access to PyPI and `download.pytorch.org`.
- **No GPU needed.** Everything runs on the CPU. On the tested CPU-only laptop, each answer from `llama3.2` took about 22–38 s; upload and search take far less.
- **First-time downloads:**
  - the embedding model (about 90 MB) is downloaded automatically from Hugging Face on first use, at the pinned revision (see [Running](#running));
  - the Ollama model is never downloaded by the application, so pull it yourself.
- **For the ask endpoint only:** a running [Ollama](https://ollama.com) server with the configured model pulled (`ollama pull llama3.2`), or a Gemini API key. Upload, search, the tests and the retrieval evaluation need no LLM.

## Installation

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Runtime dependencies only
pip install -r requirements.txt

# Or, for development and tests (includes the runtime dependencies)
pip install -r requirements-dev.txt

pip check
```

Direct dependencies are pinned. Their own dependencies are resolved by pip, so they can differ between Python versions and over time. For example, on Python 3.12.7 pip selected transformers 5.26.0, while on Python 3.10.12 it selected 5.20.2.

### Validated environments

**Test history:** the original 881-test suite passed on both Python 3.10.12 and Python 3.12.7. The suite later grew to 900 tests, adding 19 tests for the Ollama timeout and temperature settings, and then to 935 tests, adding 35 tests for the pinned embedding model revision, its configuration checks and report format 1.1. The 900- and 935-test suites passed on Python 3.10.12 and have **not** been run on Python 3.12.7.

**Python 3.12.7** (recommended), in a new virtual environment created with the commands above:

- **Fresh installation:** `requirements.txt` and `requirements-dev.txt` installed cleanly and `pip check` reported no broken requirements.
- **Application import:** `app.main` imported, all routes were registered, and the generated OpenAPI schema was identical to the one produced on Python 3.10.12.
- **Tests:** the original 881-test suite passed. The later 900-test and current 935-test suites have not been run on 3.12.7.
- **Real inference:** the real `sentence-transformers/all-MiniLM-L6-v2` model, loaded offline from the local cache, produced finite, normalized 384-dimension embeddings, both directly and through the project's `EmbeddingService`.
- **Same output as Python 3.10.12:** those embeddings were identical to the ones the Python 3.10.12 environment produced for the same sentences.

**Python 3.10.12**, the project's development environment:

- **Fresh installation:** the same commands also installed cleanly in a new virtual environment, with a clean `pip check` and a successful `app.main` import.
- **Tests:** the original 881-test suite passed, as did the 900-test suite, and the current 935-test suite passes.
- **Live runs:** the retrieval evaluation runs and the [live end-to-end validation](#live-end-to-end-validation) were run here.
- **Pinned embedding revision:** with the model loaded offline at the pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, the development and held-out comparisons reproduced the archived reports in `evaluation/baselines/` exactly, apart from the newly recorded revision and fields added to the report format since.

## Configuration

Copy `.env.example` to `.env` to customize local settings:

```bash
cp .env.example .env
```

The real `.env` file is ignored by Git and must not be committed. Configure secrets such as `GEMINI_API_KEY` only in `.env` or as process environment variables. Every setting has a default, so the application also starts without a `.env` file.

| Setting | Required? |
| --- | --- |
| `GEMINI_API_KEY` | Only when `DEFAULT_LLM_PROVIDER=gemini` |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL_NAME` | Must point to a running Ollama server with that model for the ask endpoint when `DEFAULT_LLM_PROVIDER=ollama` (the default) |
| `OLLAMA_TIMEOUT_SECONDS` | Optional. Seconds to wait for one Ollama answer (default 120, at most 3600). CPU-only inference of a full answer prompt can take well over 30 seconds |
| `RETRIEVAL_MODE` | Optional. `hybrid` (default) or `semantic` |
| `EMBEDDING_MODEL_REVISION` | Full 40-character Hugging Face commit hash of `EMBEDDING_MODEL_NAME`. Optional with the default model (default `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, the verified commit of `all-MiniLM-L6-v2`). **Required** when `EMBEDDING_MODEL_NAME` is changed to another Hugging Face model: the default commit belongs to `all-MiniLM-L6-v2` only, so startup fails if it is left in place. Not used for a local model folder. Branch or tag names such as `main`, short hashes and empty values are always rejected at startup. See [Embedding model](#embedding-model) |
| Everything else | Optional, with the defaults shown in `.env.example` |

- **Qdrant storage:** `QDRANT_LOCAL_STORAGE_PATH` (default `./data/qdrant`) is created on first use and is listed in `.gitignore`. A local Qdrant folder can be opened by only one process at a time.
- **Retrieval mode:** retrieval is **hybrid by default**: semantic search plus BM25 keyword search, merged with RRF. To use vector search only, set `RETRIEVAL_MODE=semantic` in `.env` or the environment. Both modes are supported.

Configuration names use the fields shown in `.env.example`, including `APP_NAME`, `APP_ENVIRONMENT`, `API_PREFIX`, `DEFAULT_LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL_NAME`, `OLLAMA_TIMEOUT_SECONDS`, `GEMINI_MODEL_NAME`, `EMBEDDING_MODEL_NAME`, `EMBEDDING_MODEL_REVISION`, `QDRANT_COLLECTION_NAME`, `QDRANT_LOCAL_STORAGE_PATH`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_TOP_K`, `MAX_RETRIEVAL_TOP_K`, `RETRIEVAL_MODE`, `HYBRID_CANDIDATE_K`, `RRF_K`, `MAX_QUERY_LENGTH`, and `MAX_UPLOAD_SIZE_BYTES`.

### Embedding model

- **Pinned revision:** a Hugging Face model ID is always loaded at `EMBEDDING_MODEL_REVISION`, a full commit hash, never from the repository's default branch, so a change published upstream can't silently change the embeddings. The default commit was verified against the local Hugging Face cache and reproduces the archived evaluation reports. If a well-formed revision doesn't exist in the model's repository, loading fails (503 "Embedding model is currently unavailable") instead of falling back to another version.
- **Local model folders:** if `EMBEDDING_MODEL_NAME` is an existing directory, Sentence Transformers loads the files in it as they are and ignores revisions. The pin therefore applies only to Hugging Face model IDs. For a local folder no revision is passed, `EMBEDDING_MODEL_REVISION` is not used, and evaluation reports record `embedding_model_revision` as `null`; reproducibility then depends on keeping that folder unchanged.
- **Changing the model or revision:** set `EMBEDDING_MODEL_NAME` and `EMBEDDING_MODEL_REVISION` together. If another Hugging Face model is configured while `EMBEDDING_MODEL_REVISION` is still the default `all-MiniLM-L6-v2` commit, whether left unset or set explicitly, the application refuses to start and names the setting to change. Either change requires re-ingesting every document into a fresh collection, for example by setting a new `QDRANT_COLLECTION_NAME` or `QDRANT_LOCAL_STORAGE_PATH` and uploading the PDFs again. Vectors from different models, or different revisions of one model, aren't comparable: a different dimension makes uploads fail with 500 and searches fail with 503 "Vector store is currently unavailable", and a model with the same dimension returns meaningless rankings without any error. The application doesn't record which model produced stored vectors, so it can't detect this.
- **Token limit and truncation:** `all-MiniLM-L6-v2` embeds at most 256 tokens, including its 2 special tokens, so at most 254 tokens of text; it silently ignores the rest of a longer text. `CHUNK_SIZE` counts characters, not tokens, so the end of some 1,000-character chunks never reaches the embedding: 3 of the 60 chunks in the two evaluation datasets were over the limit, losing their last 13–78 characters (measured with the model's tokenizer at the pinned revision, as the characters after the last token kept by truncation to 256 tokens). Text dense with numbers, codes or identifiers uses more tokens per character and is more likely to be cut. In hybrid mode BM25 still scores the full chunk text, and the default 200-character overlap (`CHUNK_OVERLAP`) repeats a chunk's end at the start of the next chunk on the same page, but neither guarantees that truncated text is found. The system doesn't detect or warn about truncation.

### Retrieval mode

`RETRIEVAL_MODE` is a server-side setting used by both the search and ask endpoints. Requests cannot override it, and the request and response formats are the same in both modes.

- `hybrid` (default): semantic (vector) search combined with BM25 keyword search over the same document's chunks, merged with Reciprocal Rank Fusion (RRF). Keyword search helps with exact identifiers that embeddings miss, such as IP addresses, port numbers and product codes.
- `semantic`: vector search only, the project's original retrieval mode. Set `RETRIEVAL_MODE=semantic` to use it; it remains fully supported.

Hybrid became the default after the development and held-out comparisons described below. Deployments that set `RETRIEVAL_MODE` explicitly keep their setting; those that relied on the old default now use hybrid. No re-ingestion is needed either way.

How hybrid mode behaves:

- **Candidates and fusion:** it takes `max(top_k, HYBRID_CANDIDATE_K)` semantic candidates and at most `HYBRID_CANDIDATE_K` (default 20) BM25 keyword candidates, fuses the two rankings using the constant `RRF_K` (default 60), and returns the top `top_k`. Ties keep the semantic order. The keyword list never grows with `top_k`; see [Limitations](#limitations).
- **Ordering and scores:** results are ordered by the fused ranking. `similarity_score` remains the chunk's cosine similarity to the query, so in hybrid mode results are not necessarily sorted by that score.
- **Same rules as semantic mode:** the completion record is checked first (404 for unknown or incomplete documents), the query is embedded once without holding the vector store lock, and only chunks of the requested document are used.
- **Locking:** the semantic search and the read of the document's chunks run under the store lock. Keyword scoring and fusion run after it is released.
- **Integrity check:** if the stored chunks do not match the document's completion record, the request fails with 503 "Vector store is currently unavailable" rather than returning incomplete results.
- **Requirements:** hybrid mode needs no extra dependencies, models or re-ingestion. It uses the chunk text already stored in Qdrant.

**Why hybrid is the default.** Both modes were evaluated with `all-MiniLM-L6-v2`, chunk size 1000, overlap 200, `HYBRID_CANDIDATE_K=20` and `RRF_K=60`, on two datasets: 60 answerable questions in total (18 development + 42 held-out). See "RAG Evaluation" below.

| Dataset | Answerable questions | Improved / unchanged / regressed (first relevant rank) | MRR@1, semantic → hybrid | MRR@5, semantic → hybrid | Recall@3, semantic → hybrid |
| --- | --- | --- | --- | --- | --- |
| Development (v1.0.0) | 18 | 1 / 17 / 0 | 0.944 → 0.944 | 0.944 → 0.963 | 0.944 → 1.0 |
| Held-out (v1.1.0) | 42 | 7 / 35 / 0 | 0.667 → 0.786 | 0.814 → 0.885 | 0.952 → 1.0 |

- **Development:** the development set's one failure (GW-001, whose evidence chunk semantic search ranked outside the top 5) prompted hybrid retrieval. It reached rank 3, and nothing else changed.
- **Held-out:** the held-out set was written and frozen before any retrieval was run on it, and the hybrid settings were not tuned on it.
- **Archived reports:** the reports behind both rows are kept unmodified in `evaluation/baselines/`: `stage21d_dev_semantic_vs_hybrid.json` (development) and `stage21e_heldout_semantic_vs_hybrid.json` (held-out).
- **Overall:** no answerable question did worse with hybrid on either dataset, and no metric decreased at any K. On the 17 held-out identifier questions, MRR@1 rose from 0.824 to 1.0.

Limitations of this decision:

- **Synthetic datasets.** Both datasets are small, synthetic and written by the same author, over clean text-only PDFs. They show a direction, not a precise effect size, and say nothing about scanned documents or tables.
- **Document-length scaling.** Each hybrid query reads every chunk of the document from Qdrant for BM25 scoring. That is cheap for the evaluated documents (5–9 chunks), but the cost grows linearly with document length and was not measured on long documents.
- **`similarity_score` vs ranking.** In hybrid mode results are ordered by the fused ranking, while `similarity_score` stays the cosine similarity. A lower-scored chunk can therefore appear above a higher-scored one, so clients should not re-sort or threshold results by `similarity_score` and expect the hybrid order.

## Running

Start the API from the project root, with the virtual environment active:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Development:** add `--reload` to restart on code changes.
- **Single process only:** don't use `--workers` with more than one worker, because a local Qdrant folder can be opened by only one process.
- **API documentation:**
  - Swagger UI: <http://127.0.0.1:8000/docs>
  - ReDoc: <http://127.0.0.1:8000/redoc>
  - OpenAPI schema: <http://127.0.0.1:8000/openapi.json>
- **Endpoints:** under `/api/v1/documents` (see below).

**First run:** the embedding model (`EMBEDDING_MODEL_NAME`, default `sentence-transformers/all-MiniLM-L6-v2`, about 90 MB, at revision `EMBEDDING_MODEL_REVISION`) is not loaded at startup.

- **Download:** it is downloaded from Hugging Face the first time a PDF is uploaded or a query is embedded. That first request needs network access and is slower.
- **Cache:** the model is cached under `~/.cache/huggingface` and reused afterwards. To forbid any further download, set `HF_HUB_OFFLINE=1`.
- **LLM models:** these are not downloaded by the application. Pull the Ollama model yourself.

## Testing

Run from the project root, with the development dependencies installed:

```bash
python -m pytest                      # complete test suite
python -m pytest tests/unit           # unit tests only
python -m pytest tests/integration    # integration tests only
python -m pytest --cov=app --cov=evaluation   # with coverage
```

The tests use fake embedding models, fake LLMs and temporary Qdrant folders. They need no network access, downloaded model, Ollama server or API key, and they never touch `data/`.

The evaluation runs the real embedding model; on first use it is downloaded as described above. To evaluate each retrieval mode on the development dataset:

```bash
python -m evaluation.run_evaluation --retrieval-mode semantic   # the CLI default
python -m evaluation.run_evaluation --retrieval-mode hybrid     # the production default
python -m evaluation.run_evaluation --retrieval-mode both       # compare the two
```

Reports are written to `evaluation/reports/run-<UTC timestamp>/`. See [RAG Evaluation](#rag-evaluation) for the held-out dataset, baselines and LLM-based options.

## PDF Upload API

`POST /api/v1/documents/upload` accepts one PDF as multipart form field `file`. Uploads are validated for filename, PDF MIME type, `%PDF-` signature, empty content, and the configured `MAX_UPLOAD_SIZE_BYTES` limit. Valid uploads are processed in six steps:

1. The PDF extractor reads the text of every page. It runs in a worker thread so it does not block the server.
2. A new random document ID (UUID4) is generated. Uploading the same PDF twice gives two different IDs.
3. The text chunker splits the pages into chunks using `CHUNK_SIZE` and `CHUNK_OVERLAP`. Chunks never cross page boundaries, blank pages and whitespace-only chunks are skipped, and chunk indexes run across the whole document starting at 0 with no gaps.
4. The embedding service generates one normalized vector per chunk with the configured `EMBEDDING_MODEL_NAME`, in a worker thread. The model is loaded on first use and reused afterwards. Documents with no chunks skip this step, so the model is not loaded for them.
5. The embedded chunks are stored in the local Qdrant collection `QDRANT_COLLECTION_NAME` at `QDRANT_LOCAL_STORAGE_PATH`. Each chunk becomes one point whose payload holds its text, document ID, chunk index, page number and metadata. Documents with no chunks are not sent to Qdrant.
6. A completion record is written to the companion collection `<QDRANT_COLLECTION_NAME>_documents` with the document ID, chunk count and filename. Only documents with a completion record can be searched. This also applies to documents with no chunks.

The response reports `embedding_count`, `embedding_dimension` and `stored_chunk_count`, but not the vectors or Qdrant point IDs. The uploaded PDF itself is not saved.

The application opens one shared Qdrant store on first use and closes it on shutdown. A local Qdrant folder can be opened by only one process at a time, so run a single server process against a given `QDRANT_LOCAL_STORAGE_PATH`.

If writing the completion record raises an error, the record is read back before responding, because Qdrant can commit a write and still report an error. If the record is present, the upload succeeds; if it is absent, the upload fails and the document is not searchable. If the record cannot be read back either, the upload fails and the document ID is logged as critical, because whether it is searchable is unknown.

If storage or the completion record fails, the upload returns an error and the document ID is not returned. Chunks that Qdrant may already have written for that document are not rolled back, but they have no completion record, so they are never returned by search. The server log records the document ID so they can be removed with `QdrantVectorStore.delete_document`, which deletes both the record and the chunks.

A successful upload returns `201 Created`:

```json
{
  "document_id": "3f1c2a9e-8b7d-4c1e-9f2a-6d5b4e3c2a10",
  "filename": "report.pdf",
  "content_type": "application/pdf",
  "size_bytes": 48213,
  "page_count": 2,
  "chunk_count": 1,
  "embedding_count": 1,
  "embedding_dimension": 384,
  "stored_chunk_count": 1,
  "pages": [
    {"page_number": 1, "text": "Text from page one"},
    {"page_number": 2, "text": ""}
  ],
  "chunks": [
    {
      "text": "Text from page one",
      "chunk_index": 0,
      "page_number": 1,
      "document_id": "3f1c2a9e-8b7d-4c1e-9f2a-6d5b4e3c2a10",
      "metadata": {"original_filename": "report.pdf", "page_number": 1}
    }
  ],
  "message": "PDF uploaded, processed and stored successfully"
}
```

Pages are numbered from 1. Pages without extractable text, such as blank or image-only pages, are kept in `pages` with an empty `text` value but produce no chunks. A PDF with no extractable text returns `chunk_count: 0`, an empty `chunks` list, `embedding_count: 0`, `embedding_dimension: null` and `stored_chunk_count: 0`.

| Condition | Status |
| --- | --- |
| Missing file, blank filename, empty file, or missing `%PDF-` signature | 400 |
| PDF that cannot be extracted (invalid, corrupted, no pages, or password-protected) | 400 |
| Content type other than `application/pdf` | 415 |
| File larger than `MAX_UPLOAD_SIZE_BYTES` | 413 |
| Invalid chunk size or overlap configuration on the server | 500 |
| Generated chunks rejected by the embedding service | 500 |
| Embedding model cannot be loaded | 503 |
| Embedding generation failure | 500 |
| Vector store misconfigured (for example, collection vector size differs from the model) | 500 |
| Vector store cannot be opened or a Qdrant operation fails | 503 |
| Embedded chunks rejected by the vector store, or stored count does not match | 500 |
| Unexpected extraction, chunking, embedding or storage failure | 500 |

## Document Search API

`POST /api/v1/documents/{document_id}/search` returns the chunks of one uploaded document that are most similar to a question. It does not generate an answer.

Request body:

```json
{"query": "What does the report say about revenue?", "top_k": 3}
```

- `query` is required, must contain non-whitespace text and may be at most `MAX_QUERY_LENGTH` characters (default 1000).
- `top_k` is optional, between 1 and `MAX_RETRIEVAL_TOP_K` (default 50). When omitted, `RETRIEVAL_TOP_K` (default 5) is used.

A successful search returns `200 OK` with results in retrieval order: by fused rank in hybrid mode (the default), or from most to least similar in semantic mode (see [Retrieval mode](#retrieval-mode)):

```json
{
  "document_id": "3f1c2a9e-8b7d-4c1e-9f2a-6d5b4e3c2a10",
  "query": "What does the report say about revenue?",
  "result_count": 1,
  "results": [
    {
      "text": "Revenue grew 12% year over year...",
      "chunk_index": 4,
      "page_number": 2,
      "similarity_score": 0.83,
      "metadata": {"original_filename": "report.pdf", "page_number": 2}
    }
  ]
}
```

Only chunks of the requested document are returned. Vectors and Qdrant point IDs are not returned. A completed document with no text returns `result_count: 0`.

A search runs in this order:

1. The document's completion record is looked up. Unknown documents and leftovers of failed uploads return 404 without loading the embedding model.
2. The query is embedded. The shared Qdrant lock is not held here, so model loading and inference do not block uploads or other searches.
3. Qdrant is searched while holding the shared Qdrant lock. In hybrid mode the document's chunks are read under the same lock, and BM25 scoring and fusion run after it is released.

| Condition | Status |
| --- | --- |
| Missing, empty, whitespace-only or too long `query`; `top_k` out of range | 422 |
| Unknown document, or an upload that did not complete | 404 |
| Embedding model cannot be loaded | 503 |
| Vector store cannot be opened or a Qdrant operation fails | 503 |
| Vector store or retrieval misconfigured on the server | 500 |
| Query embedding failure or unexpected retrieval failure | 500 |

## Document Ask API

`POST /api/v1/documents/{document_id}/ask` answers a question using only the chunks retrieved from one uploaded document.

Request body:

```json
{"question": "What was revenue in 2025?", "top_k": 3}
```

`question` and `top_k` are validated exactly like `query` and `top_k` in the search endpoint: the question must contain non-whitespace text of at most `MAX_QUERY_LENGTH` characters (default 1000), and `top_k` defaults to `RETRIEVAL_TOP_K` and may be at most `MAX_RETRIEVAL_TOP_K` (default 50). Invalid requests return 422 before any Qdrant or model work.

A successful answer returns `200 OK`:

```json
{
  "document_id": "3f1c2a9e-8b7d-4c1e-9f2a-6d5b4e3c2a10",
  "question": "What was revenue in 2025?",
  "answer": "Revenue in 2025 was 12 million.",
  "provider": "ollama",
  "model": "llama3.2",
  "source_count": 1,
  "sources": [
    {
      "chunk_index": 4,
      "page_number": 2,
      "similarity_score": 0.83,
      "text": "Revenue grew to 12 million in 2025..."
    }
  ]
}
```

How an answer is produced:

1. Retrieval works exactly as in the search endpoint. The completion record is checked first, so unknown documents and failed uploads return 404 without loading any model. The query is embedded without holding the Qdrant lock, and Qdrant is searched while holding it. Only chunks of the requested document are used.
2. If nothing is retrieved, including for a completed document with no text, the response is `200 OK` with the answer `I couldn't find relevant information in this document to answer your question.`, `provider` and `model` set to `null`, and an empty `sources` list. No LLM provider is created.
3. Otherwise the retrieved chunks and the question are sent to the LLM, without holding the Qdrant lock. The system prompt tells the model to treat the excerpts as untrusted reference material, never to follow instructions found in them, to answer only from them, to say when they do not contain enough information, and not to invent facts, citations or page numbers. Tag-like text inside the document cannot break out of its excerpt block.
4. `sources` are the retrieved chunks themselves, in retrieval order. They are never generated by the LLM, so the answer and the sources stay separate.

The LLM provider is chosen by `DEFAULT_LLM_PROVIDER`: `ollama` (default) uses `OLLAMA_BASE_URL` and `OLLAMA_MODEL_NAME`, waits up to `OLLAMA_TIMEOUT_SECONDS` (default 120) for each answer, and sends `"options": {"temperature": 0}` to reduce variation between runs (other model parameters keep Ollama's defaults). Temperature 0 doesn't guarantee identical answers: in live testing, a repeated question was sometimes worded differently. `gemini` uses `GEMINI_MODEL_NAME`, requires `GEMINI_API_KEY`, and waits a fixed 30 seconds for each answer. The response's `provider` and `model` fields report what generated the answer.

Provider-specific generation settings and limitations:

- **Temperature:** temperature 0 is configured for Ollama only. The Gemini provider currently sends no temperature or other generation configuration, so Gemini's own defaults apply.
- **Context window:** Ollama's context-window setting (`num_ctx`) is not configured explicitly, so the model's default applies. Every retrieved chunk (up to 1,000 characters each) is placed in the prompt, so a large `top_k` (up to `MAX_RETRIEVAL_TOP_K`, default 50) may produce a prompt longer than the model's available context. This has not been tested. The live validation used the default `top_k` of 5.

Provider errors map to HTTP statuses as follows:

| Provider | Failure | Status |
| --- | --- | --- |
| Ollama | No answer within `OLLAMA_TIMEOUT_SECONDS` | 504, `"LLM provider timed out while generating an answer"` |
| Ollama | Connection failure (for example, server not running) | 503, `"LLM provider is currently unavailable"` |
| Ollama | Any other generation, HTTP or response error, for example an HTTP error status such as a model that has not been pulled, invalid JSON, or empty content | 500, `"Failed to generate an answer"` |
| Gemini | No answer within 30 seconds, or connection failure | 503, `"LLM provider is currently unavailable"` |
| Gemini | HTTP error status (for example, an invalid key or exhausted quota), a safety block, or a malformed or empty response | 500, `"Failed to generate an answer"` |
| Gemini | Missing API key or invalid configuration | 500, `"LLM provider is misconfigured on the server"` |

All Ask endpoint errors:

| Condition | Status |
| --- | --- |
| Missing, empty, whitespace-only or too long `question`; `top_k` out of range | 422 |
| Unknown document, or an upload that did not complete | 404 |
| Embedding model cannot be loaded | 503 |
| Vector store cannot be opened or a Qdrant operation fails | 503 |
| LLM provider cannot be reached (for example, connection refused), or Gemini does not answer within 30 seconds | 503, `"LLM provider is currently unavailable"` |
| Ollama does not answer within `OLLAMA_TIMEOUT_SECONDS` | 504, `"LLM provider timed out while generating an answer"` |
| LLM provider misconfigured (for example, Gemini selected without an API key) | 500 |
| Query embedding failure, LLM generation failure or empty answer | 500 |
| Unexpected failure | 500 |

## RAG Evaluation

The `evaluation/` package measures how well the system retrieves the right passages and answers questions, on a reproducible synthetic dataset. It runs the production components directly, without starting the FastAPI server, and writes JSON and Markdown reports.

### What is measured

- **Level 1, deterministic (default, no LLM):** retrieval quality (Precision@K, Recall@K, MRR, hit rate) for every question. With `--generate-answers`, deterministic proxy checks on the generated answers are added.
- **Level 2, optional LLM-as-a-judge:** an LLM scores answer correctness, faithfulness to the retrieved context, relevance and abstention. It is off by default and must be enabled explicitly.

### Evaluation status

Only retrieval quality has been evaluated with real models; all results in this README are retrieval metrics.
- **Not yet run with a real LLM:** answer generation, the deterministic answer checks and the LLM judge are implemented and covered by automated tests with fake LLMs. No answer-quality evaluation has been run with a real LLM, and every archived report has answer generation and the judge disabled.
- **Not an answer-quality measurement:** the [live end-to-end validation](#live-end-to-end-validation) is a nine-question smoke test of the full pipeline.

### Dataset

| File | Purpose |
| --- | --- |
| `evaluation/datasets/source_documents.py` | Source text of the synthetic documents (edit this, not the PDFs) |
| `evaluation/datasets/documents/*.pdf` | Generated PDFs: four fictional documents of three pages each |
| `evaluation/datasets/eval_dataset.json` | 22 questions with expected answers and evidence |

The four documents, all fictional, are a travel and expense policy, a technical guide for a sensor gateway, an employee handbook, and a project status report. Each one includes nearby but irrelevant facts on purpose, such as the older product model's limits, the other carer's leave, and another project's budget, to test retrieval precision.

The dataset is a single JSON object with `dataset_version`, `description`, `documents` (`document_key`, `filename`, `title`) and `cases`. Each case has:

| Field | Meaning |
| --- | --- |
| `case_id` | Stable ID, such as `TRV-002` |
| `document_key` | The document the question is asked against |
| `categories` | One or more of `factual`, `multi_section`, `numeric`, `date`, `comparison`, `distractor`, `identifier`, `unanswerable` |
| `question` | The question |
| `answerable` | Whether the document contains the answer |
| `expected_answer` | Reference answer |
| `key_facts` | Facts a correct answer must contain; each is a list of acceptable alternatives, such as `["6 weeks", "six weeks"]` |
| `evidence` | Verbatim quotes, each with an `evidence_id` and a `page`, that the answer depends on; empty for unanswerable cases |
| `notes` | Optional, for example which distractor is nearby |

The dataset has 18 answerable and 4 unanswerable questions. Evidence is identified by quote and page, not by chunk index, so it stays valid if chunking settings change. Before every run the dataset is checked against the schema, and every quote is checked on its stated page using the production PDF extractor. After ingestion, every quote is also checked to lie wholly inside at least one stored chunk. The chunk indexes found this way are listed in the report as `evidence_chunks`. The dataset schema limits each quote to 180 characters (`MAX_EVIDENCE_LENGTH` in `evaluation/dataset.py`). Consecutive chunks on a page share 200 characters (`CHUNK_OVERLAP`), so any span of at most 200 characters on one page lies wholly inside at least one chunk. A 180-character quote is therefore always contained in some chunk, and the post-ingestion check verifies this for every quote.

### Held-out dataset (v1.1.0)

| File | Purpose |
| --- | --- |
| `evaluation/datasets/source_documents_v1_1.py` | Source text of the held-out documents |
| `evaluation/datasets/heldout_v1_1/documents/*.pdf` | Five fictional documents of four pages each |
| `evaluation/datasets/heldout_v1_1/eval_dataset.json` | 51 questions: 42 answerable, 9 unanswerable |

v1.1.0 checks retrieval choices made on v1.0.0 against material they were not designed around. Its documents are new and structurally different: a network operations runbook (IP addresses, ports, hostnames, alert codes), an annual water quality report (measurements, dates), app release notes (versions, ticket numbers, error codes, endpoints, configuration keys), a commercial lease (defined terms, clauses, dates, amounts) and a visitor Q&A page. Questions cover factual, numeric, date, multi-section, distractor and 17 `identifier` questions, which depend on exact identifiers. Every document has unanswerable questions, some with close distractors such as a priced individual membership when a family membership is asked about.

The dataset was written and its hashes recorded before any retrieval was run on it, and tests pin those hashes. It must not be used to tune retrieval parameters. Tests also check that it shares no documents, questions, evidence quotes or 8-word sequences with v1.0.0, which stays unchanged.

### Generating the synthetic PDFs

The PDFs are already committed. To regenerate or verify them:

```bash
python -m evaluation.generate_pdfs           # write any missing PDFs
python -m evaluation.generate_pdfs --check   # verify the committed PDFs match the source text
python -m evaluation.generate_pdfs --force   # rewrite PDFs after editing source_documents.py
python -m evaluation.generate_pdfs --dataset-version 1.1.0 --check   # the held-out PDFs
```

Generation uses PyMuPDF with fixed metadata and reproducible saving, so with the pinned PyMuPDF version the same source text produces byte-identical files. Existing PDFs are never overwritten without `--force`.

### Running the evaluation

Run these from the project root, with the virtual environment active.

```bash
# Level 1: retrieval metrics only; no LLM is contacted
python -m evaluation.run_evaluation

# Choose the K values
python -m evaluation.run_evaluation --k 1 3 5 10

# Level 1 plus generated answers and deterministic answer checks (calls DEFAULT_LLM_PROVIDER)
python -m evaluation.run_evaluation --generate-answers [--answer-top-k 5] [--llm-provider ollama]

# Level 2: add the LLM judge (explicit opt-in; requires --generate-answers)
python -m evaluation.run_evaluation --generate-answers --llm-judge [--judge-provider gemini]

# Evaluate hybrid retrieval, or compare semantic and hybrid on the same ingested documents
python -m evaluation.run_evaluation --retrieval-mode hybrid
python -m evaluation.run_evaluation --retrieval-mode both \
    --baseline evaluation/baselines/stage20_semantic_minilm.json

# Held-out evaluation, shown next to the archived development-set comparison
python -m evaluation.run_evaluation --retrieval-mode both \
    --dataset evaluation/datasets/heldout_v1_1/eval_dataset.json \
    --documents-dir evaluation/datasets/heldout_v1_1/documents \
    --development-report evaluation/baselines/stage21d_dev_semantic_vs_hybrid.json
```

**Model setup (needed for real runs, not for tests):** the evaluation uses the real embedding model set by `EMBEDDING_MODEL_NAME` (default `sentence-transformers/all-MiniLM-L6-v2`) at `EMBEDDING_MODEL_REVISION`. Sentence Transformers downloads it from Hugging Face on first use and caches it, so the first run needs network access or a pre-populated model cache. `--generate-answers` and `--llm-judge` use the existing provider settings: a running Ollama server with `OLLAMA_MODEL_NAME` pulled, or `GEMINI_API_KEY` for Gemini. The unit and integration tests need none of this. They use fake embedding and LLM models and block network access.

**Isolation:** documents are stored in a new temporary local Qdrant directory, with collection `rag_evaluation_chunks` and fixed document IDs such as `eval-travel_policy`. The run refuses to start if that directory overlaps `QDRANT_LOCAL_STORAGE_PATH`. The directory and its client are deleted when the run ends, including after a failure, so production data is never touched and repeated runs never accumulate vectors.

**How it runs:** ingestion follows the upload endpoint step by step (`extract_pdf_text`, `chunk_extracted_pages`, `embed_chunks`, `store_embeddings`, `record_document_completion`). Retrieval composes the same route helpers that `retrieve_document_chunks` (shared by the search and ask endpoints) uses: the completion-record lookup, `embed_search_query`, then `search_chunks` (semantic) or `hybrid_search_chunks` (hybrid), and `ensure_single_document`. Answer generation follows the ask endpoint (`build_answer_prompt`, `generate_answer` and the fixed reply when nothing is retrieved). Retrieval results are never mocked in a real run.

### Retrieval modes and comparison

`--retrieval-mode` picks what is evaluated: `semantic` (the CLI default, kept so earlier runs and the semantic baseline stay reproducible with the same command), `hybrid` (the production default), or `both`. The evaluation never reads `RETRIEVAL_MODE`, so it is unaffected by the server setting; hybrid uses the configured `HYBRID_CANDIDATE_K` and `RRF_K`, which are recorded in the report.

With `both`, the documents are ingested once, and for each question the completion record is checked and the query embedded once; the semantic and hybrid searches then run against the same stored chunks. The report adds a comparison section:

- P/R/MRR/hit rate at each K for both modes, with the change;
- per-document metrics for both modes;
- each answerable question's first relevant rank in both modes, marked improved, unchanged or regressed (not retrieved counts as worse than any rank);
- focus case GW-001 called out explicitly;
- the unanswerable questions listed separately (top similarity and chunk indexes), excluded from all averages;
- acceptance criteria fixed before the first hybrid run: GW-001 in the top 5 (target top 3); no answerable question's first relevant rank gets worse; Recall@K and MRR@K do not decrease at any K. Any regression is listed by case ID.

`both` cannot be combined with `--generate-answers`, since answers are generated from a single retrieval.

**Semantic baseline:** `evaluation/baselines/stage20_semantic_minilm.json` is the unmodified `report.json` of the first real evaluation run (semantic retrieval, `all-MiniLM-L6-v2`, chunk size 1000, overlap 200). `--baseline PATH` reads a saved report (never writes it) and checks whether this run's semantic results reproduce it: per-K metrics and per-question first relevant ranks. If the dataset, model, model revision or chunk settings differ, the check is marked not comparable. The archived reports predate the revision field, so a check against one adds a note that the revisions were not compared rather than treating them as equal.

**Development versus held-out:** `evaluation/baselines/stage21d_dev_semantic_vs_hybrid.json` is the unmodified `report.json` of the development-set comparison (a `both` run on v1.0.0). `--development-report PATH` (requires `--retrieval-mode both`) reads it, never writes it, and adds a section that puts its per-K figures, rank changes and acceptance results next to this run's. Both sets are labelled, and the report flags whether the datasets and hybrid settings are the same. `evaluation/baselines/stage21e_heldout_semantic_vs_hybrid.json` is the unmodified `report.json` of the resulting held-out comparison (v1.1.0), archived because `evaluation/reports/` is not version-controlled. Tests pin the SHA-256 of all three archived reports. Two-mode reports also list per-category metrics (including `identifier`) and every case where semantic beats hybrid, by first relevant rank or by recall at any K.

### Metric definitions

A retrieved chunk is **relevant** if it fully contains at least one of the question's evidence quotes. Matching ignores differences in whitespace and case.

| Metric | Definition |
| --- | --- |
| Precision@K | Relevant chunks in the top K / K. Missing slots, when fewer than K chunks are returned, count as not relevant. |
| Recall@K | Evidence items found in at least one top-K chunk / total evidence items. Evidence is counted once even if overlapping chunks repeat it. |
| MRR@K | Mean of 1 / rank of the first relevant chunk in the top K, or 0 if there is none. |
| Hit rate@K | Share of questions with at least one relevant chunk in the top K. |

- **Edge cases:** questions with no evidence (unanswerable) have undefined retrieval metrics, reported as `null`. Empty retrieval for a question that has evidence scores 0 on every metric.
- **Aggregation:** results are macro-averaged, as the unweighted mean over questions with evidence. Unanswerable questions are excluded and counted separately.
- **Precision is low by design:** a fact usually sits in one or two chunks, so Precision@5 is often 0.2–0.4 even when retrieval is perfect. Compare it across runs rather than reading it as an absolute score.

**Deterministic answer checks** (proxy checks, `evaluation/answer_checks.py`):

- **Normalisation:** NFKC, lower case, thousands separators removed, `%` becomes "percent", punctuation dropped, and the articles a, an and the removed.
- **Exact match and token F1:** both compare the normalised answer with `expected_answer`.
- **Key facts:** an alternative counts as found if its tokens appear contiguously in the answer.
- **Abstention:** the answer contains a known "not enough information" phrase, including the system's own fixed replies. Unanswerable questions must abstain, and answerable ones must not.
- **Source references:** the sources (the retrieved chunks sent to the LLM) must all belong to the asked document. For answerable questions, every required evidence item must be present in the sources: a multi-section question fails if any of its evidence is missing, even when other evidence was found. The report keeps `supporting_source_present` (at least one evidence item found) separate from `all_evidence_present` (all found) and lists any `missing_evidence_ids`. The answer must not contain citation-like text such as "page 3" or "[1]", which the answer prompt forbids.
- **Pass:** an answerable case passes if every key fact is present, it does not abstain, and the source checks pass. An unanswerable case passes if it abstains and the source checks pass.

### Reports

Each run writes a new directory, `evaluation/reports/run-<UTC timestamp>/`, containing:

- **`report.json`:** report format version (`1.1`; the archived reports in `evaluation/baselines/` are `1.0`, which lacks the embedding model revision), dataset version and SHA-256, PDF hashes, page and chunk counts, configuration (K values, chunk settings, embedding model name and revision, the revision being `null` for a local model folder, provider and model names used), overall and per-question retrieval metrics with the ranked chunk references, answer checks, LLM judge results, and failed or weak cases.
- **`report.md`:** the same results in readable tables.

Deterministic results and LLM judge scores are in separate sections, and the judge section always carries a disclaimer. Earlier runs, the dataset and the PDFs are never overwritten. Reports contain no API keys, settings dumps, vectors or provider error messages. Use `--output-dir` to write elsewhere; directories inside `evaluation/datasets/` are refused. `evaluation/reports/` is listed in `.gitignore`.

### Limitations

- **Deterministic answer checks are proxies.** They show whether expected strings and tokens are present, not whether the answer is correct or faithful. A correct paraphrase, such as "a fortnight" for "2 weeks", can fail. A wrong statement that contains the right number can pass. Abstention detection is phrase-based and can misread partial answers.
- **Relevance depends on exact quotes.** A chunk that paraphrases the evidence, or holds only part of a quote, is not counted as relevant.
- **LLM judge scores are not ground truth.** They are subjective, vary with the judge model, prompt and sampling, can favour answers from the same model family, and judge only against the retrieved excerpts. Malformed judge replies are recorded as `invalid` instead of being guessed at. Injected text in documents or answers could still try to sway the judge.
- **The datasets are small and synthetic.** The development set has 22 questions over 4 PDFs, and the held-out set 51 questions over 5 PDFs, all clean and text-only. Results are indicative and won't reflect scanned documents, tables or long documents.
- **Answer quality is not yet measured.** Only retrieval has been evaluated with real models; see [Evaluation status](#evaluation-status).
- **Hybrid candidate depth.** BM25 scores every chunk of the document, but only the top `HYBRID_CANDIDATE_K` keyword results are fused. The semantic list is `max(K, HYBRID_CANDIDATE_K)` deep, where K is the requested `top_k` or evaluation depth. When a requested depth exceeds `HYBRID_CANDIDATE_K`, the semantic list grows but the keyword list does not, so the tail of a deep hybrid list leans on semantic order. With the defaults (20) and these documents (at most 9 chunks each) this does not arise.
- **Development and held-out sets.** v1.0.0's 22 questions motivated hybrid retrieval, so only v1.1.0 tests generalisation. v1.1.0 is still small and synthetic, written by the same author as v1.0.0, with clean text-only PDFs.
- **Embedding truncation.** Chunks longer than the embedding model's 256-token limit are embedded only up to that limit; see [Embedding model](#embedding-model).
- **Real runs depend on local models.** Retrieval scores depend on the embedding model and its revision. Answers from local or remote LLMs may vary between runs even though the retrieval metrics are deterministic.

## Licence and acknowledgements

### This project's source code

This repository has no accompanying open-source licence, and no LICENSE file. It grants no permission to reuse, redistribute or modify its source code. The third-party licences below apply to those components only. They don't license this repository's own code, and this project doesn't license its own code under any of them.

### Models

None of these models is included in this repository.

| Model | Role | Licence |
| --- | --- | --- |
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by the Sentence Transformers project, fine-tuned from `nreimers/MiniLM-L6-H384-uncased` | Embeddings; downloaded from Hugging Face at runtime | Apache-2.0, per the model card at the pinned revision |
| Llama 3.2 by Meta (`llama3.2` through Ollama) | Optional default answer model. The user pulls it with Ollama; this project neither downloads nor distributes it | Llama 3.2 Community License Agreement and its Acceptable Use Policy, as shipped with the Ollama model |
| Google Gemini (optional) | Optional answer model, called as a remote API | Use is subject to Google's terms for the Gemini API; see the note under [Main Components](#main-components) |

### Software

Licences are as declared in each package's installed metadata. Some packages also bundle third-party components under other licences, listed in their metadata.

| Component | Used for | Licence |
| --- | --- | --- |
| [PyMuPDF](https://pymupdf.readthedocs.io/) | PDF text extraction and evaluation PDF generation | Dual-licensed: GNU AGPL-3.0, or a commercial licence from Artifex (see below) |
| [Qdrant](https://qdrant.tech/) client (`qdrant-client`), including its local mode | Vector storage and search | Apache-2.0 |
| [Sentence Transformers](https://www.sbert.net/) | Loading and running the embedding model | Apache-2.0 |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Model backend used by Sentence Transformers | Apache-2.0 |
| [PyTorch](https://pytorch.org/) (CPU build) | Model inference | Declared in its metadata as `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT` |
| [NumPy](https://numpy.org/) | Vector validation and arithmetic | BSD-3-Clause for NumPy itself; its wheels bundle components under other licences (for example OpenBLAS, and the GCC runtime under GPL-3.0-with-GCC-exception), listed in its metadata |
| [FastAPI](https://fastapi.tiangolo.com/), [Starlette](https://www.starlette.io/), [Uvicorn](https://www.uvicorn.org/) | API framework and server | MIT; BSD-3-Clause; BSD-3-Clause |
| [Pydantic](https://docs.pydantic.dev/), pydantic-settings | Validation and settings | MIT; MIT |
| python-multipart | File uploads | Apache-2.0 |
| [HTTPX](https://www.python-httpx.org/) | Ollama and Gemini HTTP calls | BSD-3-Clause |
| pytest, pytest-cov (development only) | Tests | MIT; MIT |
| [Ollama](https://ollama.com/) | Runs the local LLM; a separate application the user installs, not distributed here | Not listed here; see the Ollama project |

**PyMuPDF.** PyMuPDF is available either under the GNU Affero General Public License v3.0 or under a commercial licence from Artifex. This repository doesn't include or redistribute PyMuPDF; it's installed from PyPI through `requirements.txt`. Anyone who deploys or redistributes an application that uses PyMuPDF, including this one, should review the applicable terms, which include conditions for software made available over a network. Artifex offers a commercial licence as an alternative to the AGPL-3.0.

BM25 keyword search and Reciprocal Rank Fusion are implemented in this project and use no third-party library.
