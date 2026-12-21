# DocuMind – AI PDF Chatbot

**Live demo:** https://ai-pdf-chatbot-82nhqegz3mvlghnqxqpfuz.streamlit.app

![tests](https://img.shields.io/badge/tests-102%20passing-brightgreen) ![python](https://img.shields.io/badge/python-3.12-blue) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

Upload PDFs, then ask questions and get answers with the source file and page shown for every answer. Choose per chat whether answers come from **your documents**, **the web**, or **both**.

Built with Streamlit, Google Gemini, ChromaDB, PyMuPDF and SQLite.

| Home | My documents |
|---|---|
| ![Home](docs/screenshots/dashboard.png) | ![Documents](docs/screenshots/documents.png) |
| **Upload (background processing)** | **Settings** |
| ![Upload](docs/screenshots/upload.png) | ![Settings](docs/screenshots/settings.png) |

> Screenshots use a sample PDF and an offline test model. Add your own chat screenshot as `docs/screenshots/chat.png` to show real answers.

## Highlights

- **Three answer modes** – Documents, Web, or Documents + Web, with cited sources (file and page, or web links).
- **Hybrid retrieval** – meaning-based search (Gemini embeddings in ChromaDB) combined with BM25 keyword search, merged by reciprocal rank fusion.
- **Document isolation** – each question searches only the PDFs you tick; deleting one never touches another.
- **Scanned PDFs** – pages without text are read with Gemini vision (OCR).
- **Background processing** – uploads are processed in a worker pool with live progress; stuck jobs are recovered automatically.
- **Streaming answers, voice in/out, chat export** (Markdown / PDF).
- **Resilient web search** – Gemini's Google Search first, then a free multi-engine fallback (DuckDuckGo, Bing, Brave, Yahoo).
- **Safe by default** – API key only from `.env` / secrets, upload validation and size limits, no document text in logs.
- **Tested** – 100+ tests run against a fake Gemini, so CI needs no key (see `.github/workflows/tests.yml`).

## How it works

```
PDF -> PyMuPDF text (+ Gemini OCR) -> word chunks -> Gemini embeddings -> ChromaDB
Question -> embedding + BM25 -> fused top passages -> Gemini answer (streamed) -> sources
```

Code layout: `views/` (pages), `components/` (UI pieces), `utils/` (RAG, database, jobs, web search, export), `tests/`.


## Run it locally

```bash
cd ai-pdf-chatbot
python3 -m venv .venv            # skip if you already have one
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env             # then open .env and paste your key
streamlit run app.py
```

`.env` needs one line:

```
GEMINI_API_KEY=your-key-here
```

The key is only read on the server. It is never shown in the UI or written to logs, and `.env` is listed in `.gitignore`.

## Deploy it

**Docker (any server or your own machine)**

```bash
docker build -t documind .
docker run -p 8501:8501 -e GEMINI_API_KEY=your-key -v documind-data:/data documind
```

Open http://localhost:8501. The volume keeps documents and chats between restarts.

**Streamlit Community Cloud (free link for a portfolio)**

1. Push this project to a **public GitHub repo** (`.env` and `data/` are git-ignored, so your key and PDFs stay private).
2. At share.streamlit.io choose the repo and `app.py`, then open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-key"
   TAVILY_API_KEY = "your-tavily-key"   # optional, makes Web mode reliable on a hosted server
   ```
3. Deploy. The app reads the key from Secrets; it is never in the code.

**Before you share a public link**

- Visitors can **continue as a guest** (a temporary private workspace, deleted after 24 hours) or create an account to keep their files. Either way each gets a **private workspace**: documents, chats and settings are visible only to their owner. Visitors still share **your** API key, so free-tier limits are shared.
- Use a dedicated key and set a quota or budget cap in Google AI Studio. Upload only non-sensitive PDFs. Delete test data from *My documents* when you are done.
- Cloud free tiers reset storage on restart, so uploaded documents may disappear. That is normal for a demo.
- Accounts are basic (username and password, hashed). Before real customers, add email verification, password reset and a per-user usage limit. You are logged out when you refresh the page.

## Using the app

1. **Upload documents** – drag in one or more PDFs. They are processed **in the background** (Uploading → Extracting text → Generating embeddings → Indexing → Completed), so you can keep using the app; progress shows on the Upload and My documents pages. Scanned (image-only) pages are read with Gemini vision (OCR), so scanned PDFs work too.
2. **My documents** – tick the boxes of the PDFs you want, then press **Chat with selected**. Each document can also be deleted (with confirmation) or retried if it failed.
3. **Chat** – choose **Answer from**:
   - **Documents** – only the PDFs you pick. If the answer isn't in them, it says so.
   - **Web** – searches the internet. No documents needed.
   - **Documents + Web** – your PDFs first, plus the web for what they don't cover. Sources show both (file and page, and web links).

   Answers stream in as they are written. Search combines meaning (embeddings) with exact keywords, so names, numbers and codes are found too. Conversations are saved and listed in the sidebar; the **⋯** menu can export one as **Markdown** or **PDF**.
   - **Listen** under every answer reads it aloud using your browser's built-in voice (free, no API). Press again to stop.
   - **Voice** lets you record a question with the microphone. Gemini turns it into text and it is sent as your question.
   - Web answers use Gemini's Google Search. If that is unavailable (quota or billing), the app falls back to a free DuckDuckGo search, opens the top result pages and reads their text.
4. **Settings** – display name, passages per answer, **feature switches** (Listen, Voice, Web search), and the **answer model** (choose a preset or type any Gemini model name).

The same PDF is never indexed twice (matched by SHA-256 hash). Each document's chunks are tagged with its own id, so answers never mix PDFs you did not select.

## Configuration (optional, in `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Required |
| `MAX_UPLOAD_MB` | 25 | Per-file upload limit. Keep it equal to `maxUploadSize` in `.streamlit/config.toml` |
| `MAX_PAGES` | 500 | Reject PDFs longer than this |
| `APP_NAME` | DocuMind | Name shown in the sidebar |
| `DEFAULT_TOP_K` | 5 | Passages sent to Gemini per question |
| `TAVILY_API_KEY` | – | Optional. Tavily search key (free plan); used first for Web mode, with DuckDuckGo as backup. Recommended when hosted online |
| `ALLOW_GUESTS` | true | Show the "Continue as guest" button |
| `GUEST_HOURS` | 24 | Hours before a guest workspace and its files are deleted |
| `REQUIRE_LOGIN` | true | Accounts with private workspaces. Set `false` for a single-user install on your own computer |
| `WEB_SEARCH_REGION` | in-en | Country preference for the free search (e.g. `us-en`, `wt-wt`) |
| `WEB_SEARCH_TIMEOUT` | 10 | Seconds to wait for the free web search |
| `WEB_FETCH_PAGES` | 3 | How many top web results to open and read (0 = snippets only) |
| `WEB_PAGE_CHARS` | 6000 | Text kept per web page |
| `BACKGROUND_JOBS` | true | Process uploads in the background (set false to wait on the page) |
| `BACKGROUND_WORKERS` | 2 | Documents processed at the same time |
| `OCR_ENABLED` | true | Read scanned pages with Gemini vision |
| `OCR_MAX_PAGES` | 30 | Most scanned pages read per document |
| `OCR_DPI` | 150 | Resolution used for scanned pages |
| `GENERATION_MODEL` | gemini-3.5-flash-lite | Default answer model (can be overridden in Settings) |
| `DATA_DIR` | `./data` | Where the database, PDFs, vector index and logs live |

## Project layout

```
app.py              entry point and page router
views/              the pages (dashboard, upload, documents, chat, settings)
components/         reusable UI pieces (sidebar, cards, chat, upload)
utils/              backend: config, database, pdf_loader, embeddings, chatbot, rag, documents
assets/styles.css   the design system
tests/              pytest suite (uses a fake Gemini, no key or network needed)
data/               created at run time (git-ignored)
```

Pages live in `views/` rather than `pages/` because Streamlit automatically builds its own navigation from a `pages/` folder, which would clash with the custom sidebar.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Command-line helpers

```bash
python process_pdf.py path/to/file.pdf   # index a PDF without the UI
python test_search.py "your question"    # search indexed documents
python test_answer.py "your question"    # full answer with sources
python reset_database.py                 # wipe data/ (asks first; never touches .env)
```

## Notes

- Large PDFs take longer because every chunk is embedded; scanned pages take longer still (one Gemini call per page, up to `OCR_MAX_PAGES`).
- If the server is restarted mid-processing, the document is marked Failed and can be retried. A browser refresh does not interrupt background processing.
- If a key was ever committed to GitHub, rotate it in Google AI Studio.
- Documents you indexed with the old version of the app are not shown; upload them again (they are not deleted from disk).
