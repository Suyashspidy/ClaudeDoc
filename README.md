# ClaudeDoc — AI Document Quality Assurance Agent

ClaudeDoc is an AI-powered document QA system that automatically inspects scanned
PDFs and images for quality defects — missing pages, blank pages, skew, folded
corners, and foreign objects — and produces a structured, page-by-page quality report with an overall
quality score and an optional plain-English narrative.

It is built for **document-processing companies, archives, and enterprise scanning
workflows** (e.g. high-volume production scanning), where large batches of scanned
documents need automated quality control before being accepted into a repository.

---

## What it does

You upload a scanned PDF (or image). ClaudeDoc runs it through an asynchronous
detection pipeline and returns a JSON report containing:

- a **per-page list of detected issues** with severity, location, confidence, and a recommended action,
- a **quality score** for every page and an **overall document score** (0–100),
- a **summary** of critical / warning / info issues,
- an optional **AI-generated narrative** summarising the document's condition.

### Detection modules

| Module | Status | What it finds |
|---|---|---|
| **Missing Pages** | ✅ Active | Gaps in printed page-number sequences (via the PDF text layer) and metadata page-count mismatches |
| **Blank Pages** | ✅ Active | Pages with no character-sized mark. You can keep them or download a copy of the PDF without them |
| **Skew / Rotation** | ✅ Active | Pages tilted up to 20°, with the angle in degrees, from how well the text rows line up |
| **Folded Corners** | ✅ Active | A straight diagonal crease that cuts off a page corner |
| **Foreign Objects** | ✅ Active | Pages with a card, receipt, slip, bookmark or similar item lying on them. It flags the whole page and does not mark where the object is |
| **Scanner Artifacts** | ⏸️ Disabled | Dirty-scanner streak lines. Present in the codebase but not wired into the pipeline (too many false positives on text). |

> **Note:** The `foreign_object.py` (an older YOLO detector, replaced by
> `foreign_object_classifier.py`) and `scanner_artifact.py` modules exist in the source
> tree but are **not** part of the live pipeline. Only the five "Active" modules above
> run today. The foreign-object module needs `torch`, `torchvision` and the model file
> `pipeline/fo_classifier_effv2s.pt`; if any is missing, it is skipped with a warning in
> the log and the other modules still run.

---

## Architecture

```
┌──────────────┐     upload      ┌──────────────┐    enqueue     ┌──────────────┐
│   Streamlit  │ ──────────────► │   FastAPI    │ ─────────────► │    Redis     │
│   frontend   │ ◄────────────── │   backend    │ ◄───────────── │   (broker)   │
└──────────────┘   poll status   └──────────────┘    results     └──────┬───────┘
                                                                         │
                                                                  ┌──────▼───────┐
                                                                  │    Celery    │
                                                                  │    worker    │  ← runs the QA pipeline
                                                                  └──────────────┘
```

- **Backend:** FastAPI (REST API) + Celery (async job processing) + Redis (broker/result store)
- **Document processing:** PyMuPDF (page rasterisation + text-layer extraction) and OpenCV (image analysis)
- **Detectors:** Python/OpenCV modules, plus a PyTorch image classifier (EfficientNetV2-S) for foreign objects, orchestrated by `DocumentQAPipeline`
- **Report narrative:** Google Gemini API (optional; falls back to a templated summary if no key is set)
- **Frontend:** Streamlit drag-and-drop UI with an issues table, copy-paste page list, and JSON download
- **Deployment target:** optionally an AMD ROCm GPU host (e.g. DigitalOcean MI300X) to speed up the foreign-object classifier; it also runs on CPU, more slowly, and the other detectors use only the CPU

### Project structure

```
ClaudeDoc/
├── backend/
│   └── app/
│       ├── detectors/          # detection modules
│       │   ├── blank_page.py        ✅ active
│       │   ├── skew.py              ✅ active
│       │   ├── folded_page.py       ✅ active
│       │   ├── missing_page.py      ✅ active
│       │   ├── foreign_object_classifier.py  ✅ active
│       │   ├── foreign_object.py    ⏸️ old YOLO version, not used
│       │   └── scanner_artifact.py  ⏸️ disabled
│       ├── services/
│       │   ├── pipeline.py          # orchestrates the detectors → QAReport
│       │   ├── pdf_processor.py     # PyMuPDF page extraction + metadata
│       │   ├── annotator.py         # draws issue overlays on page thumbnails
│       │   ├── quality_scorer.py    # per-page and document scoring
│       │   └── report_generator.py  # Gemini narrative + (optional) PDF builder
│       ├── models/schemas.py        # Pydantic report schema
│       ├── api/routes.py            # FastAPI endpoints
│       ├── worker.py                # Celery task definitions
│       └── main.py                  # FastAPI app entry point
├── frontend/app.py                  # Streamlit UI
├── huggingface/app.py               # single-process entry point for HF Spaces
├── config/settings.py               # centralised configuration / thresholds
├── docker/                          # Dockerfiles (backend, worker, frontend)
├── docker-compose.yml
├── sample_docs/generate_samples.py  # generates synthetic test PDFs
├── requirements.txt
├── requirements-rocm.txt            # AMD ROCm GPU variant of dependencies
└── .env.example
```

---

## Installation

### Prerequisites

- **Python 3.10+**
- **Redis** (for Celery broker/result backend)
- A **Google Gemini API key** *(optional — only needed for the AI narrative; without it, a templated summary is used)*

### Option A — Docker (recommended)

```bash
git clone https://github.com/Suyashspidy/ClaudeDoc.git
cd ClaudeDoc

# 1. Create your environment file
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (optional but recommended)

# 2. Build and start all services (backend + worker + Redis + frontend)
docker-compose up --build
```

Then open:

- **Frontend (Streamlit):** http://localhost:8501
- **API docs (Swagger):** http://localhost:8000/docs
- **API base URL:** http://localhost:8000/api/v1

### Option B — Local (without Docker)

```bash
git clone https://github.com/Suyashspidy/ClaudeDoc.git
cd ClaudeDoc

# 1. Install dependencies
pip install -r requirements.txt
#   For AMD ROCm GPU hosts, use the ROCm variant instead:
#   pip install -r requirements-rocm.txt

# 2. Environment
cp .env.example .env
#   Set GOOGLE_API_KEY in .env (optional)

# 3. Make sure Redis is running on localhost:6379
#    (e.g. `redis-server`, or via Docker: `docker run -p 127.0.0.1:6379:6379 redis`;
#    plain `-p 6379:6379` would open Redis, which has no password, to your network)

# 4. Start the services (each in its own terminal)

# Terminal 1 — API
uvicorn backend.app.main:app --reload --port 8000

# Terminal 2 — Celery worker
celery -A backend.app.worker.celery_app worker --loglevel=info

# Terminal 3 — Streamlit frontend
streamlit run frontend/app.py --server.address 127.0.0.1

# (optional) Terminal 4 — generate synthetic test documents
python sample_docs/generate_samples.py
```

> The frontend talks to the API at `API_BASE`, which defaults to
> `http://127.0.0.1:8000/api/v1`. To use a remote backend, set `API_BASE` to its
> `https://` address. The login screen refuses plain `http://` to another machine
> unless `ALLOW_INSECURE_HTTP=true`.

---

## Configuration

All settings live in `config/settings.py` and can be overridden via environment
variables in `.env`. The most relevant ones:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Google Gemini API key for the AI narrative *(optional)* |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Gemini model used for report narration |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `CELERY_BROKER` | `redis://localhost:6379/0` | Celery broker URL |
| `CELERY_BACKEND` | `redis://localhost:6379/1` | Celery result backend URL |
| `USE_GPU` | `true` | Run the foreign-object classifier on the GPU (CUDA or ROCm) when PyTorch finds one; otherwise it uses the CPU |
| `ROCM_VISIBLE_DEVICES` | `0` | Which ROCm device to use |
| `MAX_UPLOAD_SIZE_MB` | `200` | Maximum upload size |
| `BLANK_PAGE_MIN_MARK_PX` | `10` | Smallest mark that counts as content, on a page scaled to 1400 px |
| `SKEW_THRESHOLD_DEGREES` | `2.0` | Minimum skew angle to flag |
| `MAX_PAGES` | `2000` | Longest PDF accepted |
| `MAX_PAGE_PIXELS` | `6000000` | A rendered page is scaled down to at most this many pixels |
| `MAX_IMAGE_PIXELS` | `100000000` | Largest image file accepted |
| `AUTH_SECRET_KEY` | blank | Signs login tokens. Blank = a random key is made once and stored next to the user database |
| `USER_DB_PATH` | `users/users.db` | Login accounts and who owns each job. A relative path counts from the repository root |
| `TOKEN_LIFETIME_HOURS` | `12` | How long a login lasts |

---

## Login

Every API route except `/health` and the docs needs a login, and each user sees
only the jobs they uploaded. There is no sign-up page: an admin adds accounts
from the command line, where the API runs.

```bash
cd backend
python -m app.users add alice        # asks for the password (10+ characters)
python -m app.users passwd alice     # also logs alice out everywhere
python -m app.users remove alice     # her jobs can no longer be opened, even by a new "alice"
python -m app.users list

# Docker
docker compose exec api python -m app.users add alice
```

After 5 wrong passwords for one username, that username is locked for 15 minutes,
across all API processes. Jobs uploaded before login existed have no owner, so
nobody can open them.

The user database and its signing key (`secret.key`, next to it) can be used to
make logins, so they are readable only by the account that runs the API. Keep them
out of backups that others can read.

> **The local and Docker setups are reachable from this PC only.** In them the
> frontend (8501), the API (8000) and Redis (6379) listen on `127.0.0.1`:
> - `streamlit run`: `.streamlit/config.toml` sets this, but Streamlit reads it only
>   when started from the repository root. From another folder, pass
>   `--server.address 127.0.0.1` yourself.
> - Docker: `docker-compose.yml` publishes every port on `127.0.0.1`. Use Docker
>   Engine 28 or later: older versions let other machines on the same local network
>   reach ports published on `127.0.0.1`.
> - `huggingface/app.py` is the exception: it is for Hugging Face Spaces and listens
>   on all interfaces (`0.0.0.0:7860`). Do not run it on a PC you want to keep private.
>
> Streamlit serves plain `http://`, so do not open it to other machines without an
> HTTPS reverse proxy (such as Caddy or nginx) in front of it; otherwise login
> passwords cross the network unencrypted.

## Uploaded files

Every upload is checked before any detector opens it:
- its content must match its extension (a renamed file is refused);
- password-protected PDFs, PDFs over `MAX_PAGES` pages and images over
  `MAX_IMAGE_PIXELS` are refused, and nothing is kept;
- pages are rendered at no more than `MAX_PAGE_PIXELS` pixels and 10,000 pixels
  a side, so a crafted page size cannot use up memory.

The API sends no CORS headers: only the Streamlit server calls it, so no website
open in your browser can. Failure details go to the server log, not to the screen.

The foreign-object model loads with `weights_only=True`, so the checkpoint cannot
run code. `torch` stays at 2.9.1 to match the ROCm image; its open advisories
concern loading untrusted model files or TorchScript, which the app does not do.

---

## API reference

Base path: `/api/v1`. Log in first, then send the token on every request as
`Authorization: Bearer <access_token>`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/auth/login` | `{"username": ..., "password": ...}`; returns an `access_token` |
| `GET` | `/auth/me` | The logged-in username |
| `POST` | `/upload` | Upload a PDF/image; returns a `job_id` |
| `GET` | `/status/{job_id}` | Poll job progress (0–100%) and state |
| `GET` | `/report/{job_id}` | Full JSON QA report |
| `GET` | `/report/{job_id}/pdf` | Download a PDF report (if generated) |
| `GET` | `/report/{job_id}/page/{page_num}` | Annotated page thumbnail |
| `GET` | `/document/{job_id}/page/{page_num}` | Small preview of an uploaded PDF page |
| `POST` | `/document/{job_id}/delete-blank-pages` | Copy of the PDF without the chosen blank pages: `{"pages": [4, 11]}`. The upload is not changed |
| `DELETE` | `/job/{job_id}` | Delete a job and its files |

Interactive Swagger docs: **http://localhost:8000/docs**

### QA report schema (abridged)

```json
{
  "document_name": "contract.pdf",
  "total_pages": 12,
  "processing_time_seconds": 18.4,
  "overall_quality_score": 72.5,
  "issues_summary": { "critical": 2, "warnings": 3, "info": 1 },
  "pages": [
    {
      "page_number": 3,
      "quality_score": 65.0,
      "issues": [
        {
          "type": "folded",
          "severity": "critical",
          "description": "Folded corner detected at bottom-right (15% of the page's short side).",
          "location": "bottom-right",
          "confidence": 0.85,
          "recommended_action": "Unfold the page and rescan."
        }
      ]
    }
  ]
}
```

---

## Running tests

```bash
pytest backend/tests/ -v
```

Covers blank-page, skew, folded-page, missing-page, scanner-artifact, and
quality-scoring logic, and blank-page deletion.

### Golden set

`pipeline/build_golden_set.py` builds about 2,500 labelled images for the blank, skew
and fold detectors from the scanned books in `Data/` (not in the repository). Blank and
near-blank pages are real and labelled by eye; rotations and folds are synthetic.

```bash
python pipeline/build_golden_set.py
python pipeline/eval_golden_set.py --split dev    # tune on this
python pipeline/eval_golden_set.py --split test   # report this
```

---

## Roadmap

- **Foreign-object detection** — measure it on real scanner pages with objects on them
  (so far it is tested on phone photos and synthetic pages), and reduce false flags on
  photo-heavy pages such as yearbooks and brochures.
- Check the skew and folded-corner detectors on real defective scans; the golden set
  uses synthetic ones.
- Re-evaluate scanner-artifact detection with a more precise, lower-false-positive
  algorithm.

---

## License

MIT
