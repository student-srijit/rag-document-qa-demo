# Document Q&A demo (RAG)

A small chatbot that answers questions only from a set of documents, shows the passages it
used, and says "I could not find this" when nothing matches. The sample documents belong to a
fictional dental clinic (all names, prices and phone numbers are made up).

Stack: Python, FastAPI, sentence-transformers (or TF-IDF), a one-page chat UI, pytest.

Built with the help of an AI coding assistant (Claude Code); the code was run and tested, and
the numbers below come from the evaluation script in `eval/`.

## Run it

```
python -m venv .venv
.venv\Scripts\activate                 # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
uvicorn rag_demo.main:app --port 8000
```

Open http://localhost:8000. The first start downloads the small embedding model
(`all-MiniLM-L6-v2`, about 90 MB) once.

Put your own `.md`, `.txt` or text-based `.pdf` files in `docs/` (or set `RAG_DOCS_DIR`)
and restart.

| Setting (environment variable) | Meaning |
|---|---|
| `RAG_RETRIEVER` | `embedding` (meaning-based), `tfidf` (keywords, no download) or `auto` (default: embedding if installed) |
| `RAG_MIN_SCORE` | Best-match score below which the bot refuses. Default 0.30 (embedding) or 0.12 (tfidf). Tune it on your own questions. |
| `RAG_DOCS_DIR` | Folder with the documents |
| `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY` | Optional. Any OpenAI-compatible chat API. If set, the answer is written by the LLM from the retrieved passages only; if the call fails, the bot falls back to showing the best sentences. |

## API

- `POST /ask` with `{"question": "..."}` returns `answer`, `answered`, `mode`
  (`extractive`, `llm` or `no_answer`), `retriever` and `sources` (file, heading or page,
  text, score).
- `GET /health`, `GET /` (chat page).

## How good is it? (measured, not promised)

`python eval/run_eval.py embedding` runs 20 answerable questions, 5 questions outside the
documents and 3 questions on the same topic that the documents do not cover.

| | embedding | tf-idf |
|---|---|---|
| Best passage comes from the right file | 17 / 20 | 16 / 20 |
| Right file within the top 3 passages | 20 / 20 | 20 / 20 |
| Expected fact within the top 3 passages | 19 / 20 | 19 / 20 |
| Expected fact in the final answer (no LLM) | 16 / 20 | 14 / 20 |
| Questions outside the documents refused | 4 / 5 | 5 / 5 |
| Same-topic questions not covered, refused | **0 / 3** | **0 / 3** |

Read this honestly:

- The right passage is almost always shown (19 of 20), but without an LLM the bot picks the
  best sentences by word overlap, and gets the fact into the answer text 16 of 20 times.
- It does **not** reliably say "I don't know" for questions that are close to the documents'
  topic but not covered (for example "Do you offer dental implants?"): it answers with the
  closest passage. Unrelated questions are refused. Using an LLM with the instruction to
  answer only from the passages is the usual fix; that mode is covered by tests with a mocked
  API, but I have **not** measured it with a real LLM, so I make no accuracy claim for it.
- 20 questions on 3 short documents is a small test. Results on real, longer, messier
  documents will differ, which is why a client project starts with testing on their own
  questions.
- Scanned PDFs (pictures of text) have no text layer and need OCR first, which is not included.

## Tests

```
pytest tests -q
```

32 tests, no network and no model download needed: chunking (including wrapped bullets), PDF
pages, retrieval, refusals, the LLM call with a mocked API (success, HTTP errors, bad JSON,
network failure, fallback), and the API.

## Layout

```
rag_demo/chunking.py   split documents into passages (headings, bullets, PDF pages)
rag_demo/retriever.py  TF-IDF and embedding retrieval
rag_demo/answer.py     refusal, extractive answer, optional LLM answer
rag_demo/app.py        FastAPI app
static/index.html      chat page
eval/                  question set and report script
docs/                  fictional sample documents
```
