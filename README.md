# PromptSmith

**Cut LLM API costs by optimizing prompts with codebase context.**

PromptSmith is a context-aware prompt optimizer for developers. It indexes a local Python repository, detects prompt anti-patterns, injects relevant code signatures, and rewrites your prompt so one LLM call works instead of 3–4 iteration rounds.

---

## Why PromptSmith?

Developers waste iterations because prompts lack codebase context and suffer from structural anti-patterns:

| Problem | Symptom | Cost |
|---------|---------|------|
| Vague intent | Model invents wrong APIs | Extra turns |
| No output schema | Unparseable free text | Manual cleanup |
| Missing constraints | Long, rambling answers | Higher token bills |
| No code context | Hallucinated function names | Rewrite + re-run |

PromptSmith fixes this offline for retrieval + analysis, and uses **NVIDIA NIM free tier** only for rewrite / judge calls.

---

## Architecture

```
┌─────────────────┐     HTTP      ┌──────────────────────────────┐
│  Streamlit UI   │ ────────────► │  FastAPI (backend)           │
│  frontend/app.py│               │  /index  /analyze            │
│  :8501          │ ◄──────────── │  /optimize  /evaluate        │
└─────────────────┘               └──────────────┬───────────────┘
                                                 │
                    ┌────────────────────────────┼────────────────────────┐
                    ▼                            ▼                        ▼
            ┌───────────────┐          ┌─────────────────┐      ┌──────────────────┐
            │ tree-sitter   │          │ sentence-       │      │ NVIDIA NIM       │
            │ Python AST    │          │ transformers    │      │ integrate.api.   │
            │ → chunks      │          │ all-MiniLM-L6   │      │ nvidia.com/v1    │
            └───────┬───────┘          │ (local CPU)     │      │ Llama 3.1 405B   │
                    │                  └────────┬────────┘      └──────────────────┘
                    └────────────► ChromaDB ◄───┘
                                   ./chroma_db
                                   (persistent)
```

**100% free & open-source stack**

| Layer | Tool | Why |
|-------|------|-----|
| LLM | NVIDIA NIM free tier | OpenAI-compatible, 40 RPM, no credit card |
| Embeddings | `all-MiniLM-L6-v2` | Local CPU, no API |
| Vector DB | ChromaDB | Local, persistent |
| Parser | tree-sitter + tree-sitter-python | Accurate AST chunks (stdlib `ast` fallback) |
| Tokens | tiktoken | Cost estimation |
| Backend | FastAPI | Async + auto docs |
| Frontend | Streamlit | Single-file dashboard |

---

## Requirements

- **Python 3.11 or 3.12** (recommended). Avoid 3.13+ if packages lack wheels.
- A free **NVIDIA API key** from [build.nvidia.com](https://build.nvidia.com)
- ~2 GB disk for `sentence-transformers` / PyTorch CPU wheels on first install

---

## Quick start

### 1. Get a free NVIDIA API key

1. Go to [https://build.nvidia.com](https://build.nvidia.com)
2. Sign up
3. Create / copy an API key

### 2. Configure environment

From the project root (`promptsmith/`):

```powershell
copy .env.example .env
```

Edit `.env`:

```
NVIDIA_API_KEY=nvapi-your_key_here
```

Optional model override (faster if 405B is slow):

```
NVIDIA_MODEL=nvidia/nemotron-3-super-120b-a12b
```

### 3. Backend

Open a terminal in the project root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Load the API key, then start the API (still from `backend/`, with the venv active).  
On **PowerShell**:

```powershell
# Load .env from project root (simple approach)
Get-Content ..\.env | ForEach-Object {
  if ($_ -match '^\s*#' -or $_ -notmatch '=') { return }
  $k, $v = $_.Split('=', 2)
  [Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim(), 'Process')
}

# Or set manually:
# $env:NVIDIA_API_KEY = "nvapi-your_key_here"

$env:CHROMA_PATH = "..\chroma_db"
$env:DEFAULT_REPO_PATH = "..\demo_repo"

uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- **API:** http://localhost:8000  
- **Docs:** http://localhost:8000/docs  
- **Health:** http://localhost:8000/health  

### 4. Frontend

Open a **second** terminal:

```powershell
cd frontend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

$env:BACKEND_URL = "http://localhost:8000"
streamlit run app.py
```

- **Dashboard:** http://localhost:8501  

### 5. Try the demo

1. Open http://localhost:8501  
2. Paste: `Generate tests for user authentication`  
3. Intent: `Generate unit tests for UserService.authenticate`  
4. Repo path: `../demo_repo` (or absolute path to `demo_repo`)  
5. Click **Analyze & Optimize**  
6. Expand **Code Context Injected** — you should see `services/auth.py` functions  

---

## macOS / Linux

Same flow; activate the venv with:

```bash
source backend/.venv/bin/activate   # backend terminal
source frontend/.venv/bin/activate  # frontend terminal
```

Export env vars:

```bash
export NVIDIA_API_KEY=nvapi-your_key_here
export CHROMA_PATH=../chroma_db
export DEFAULT_REPO_PATH=../demo_repo
export BACKEND_URL=http://localhost:8000
```

---

## API

| Method | Route | Body | Description |
|--------|-------|------|-------------|
| `GET` | `/health` | — | Health + chunk count |
| `POST` | `/index` | `{ "repo_path": "../demo_repo" }` | Index Python repo |
| `POST` | `/analyze` | `{ "prompt", "intent?", "repo_path" }` | Anti-pattern report |
| `POST` | `/optimize` | `{ "prompt", "intent", "repo_path" }` | Rewrite with context |
| `POST` | `/evaluate` | `{ "original_prompt", "optimized_prompt", "test_input" }` | A/B quality + cost |

---

## Demo scenario

### Before (vague)

```
Write tests for the user stuff
```

Typical result: **4 iterations**, ~1200 tokens, vague unstructured output, invented method names.

### After (PromptSmith)

```
Generate pytest unit tests for UserService.authenticate(email: str, password: str) -> User
in services/auth.py. Cover: valid credentials, invalid password, inactive user.
Return JSON array of objects with keys: test_name, code, expected_assertion.
Max 3 tests. Be concise — no prose outside the JSON.
```

Typical result: **1 iteration**, ~400 tokens, structured JSON, real signatures from the index.

---

## What the dashboard shows

| Panel | Content |
|-------|---------|
| Left — Input | Prompt textarea, intent, repo path, optional eval test input |
| Right — Optimized Prompt | Rewritten prompt ready to copy |
| Metrics | Original tokens · Optimized tokens · Reduction % |
| Issues Found | Anti-patterns with High / Medium / Low severity |
| Code Context Injected | Files + function/class names from ChromaDB |
| A/B Evaluation | Side-by-side tokens, cost, latency + LLM-as-judge score |

---

## Anti-patterns detected

| Pattern | Severity | Rule |
|---------|----------|------|
| `AMBIGUOUS_OUTPUT` | High | No JSON / XML / schema / format mention |
| `MISSING_CONTEXT` | High | Intent set but top-3 code hits not referenced |
| `UNSTRUCTURED` | High | Asks for code/data without structure |
| `VERBOSE_SYSTEM` | Medium | Prompt > 500 tokens |
| `NO_CONSTRAINTS` | Medium | No max length / brevity instruction |
| `FEW_SHOT_BLOAT` | Low | More than 3 example markers |

Score starts at **10**, −2 High, −1 Medium, −0.5 Low.

---

## Demo repository

`demo_repo/` is a small FastAPI e-commerce project used for first-run demos:

```
demo_repo/
├── models.py              # User, Order, Product (Pydantic)
├── services/
│   ├── auth.py            # UserService.authenticate / register
│   └── orders.py          # OrderService.create_order / get_history
├── routes/
│   └── api.py             # FastAPI endpoints
└── utils/
    └── validators.py      # Email + password strength
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | *(required for optimize/evaluate)* | Free key from build.nvidia.com |
| `NVIDIA_MODEL` | `meta/llama-3.1-405b-instruct` | Optimizer / judge model |
| `CHROMA_PATH` | `./chroma_db` | Persistent vector store path |
| `DEFAULT_REPO_PATH` | `./demo_repo` | Pre-indexed on startup |
| `BACKEND_URL` | `http://localhost:8000` | Frontend → API base URL |

If 405B is slow or unavailable, set:

```
NVIDIA_MODEL=nvidia/nemotron-3-super-120b-a12b
```

Rate limits (429) are retried with exponential backoff (max 3 attempts).

---

## Design guarantees

- **LLM calls** → NVIDIA NIM only (`https://integrate.api.nvidia.com/v1`)
- **Embeddings** → local `SentenceTransformer("all-MiniLM-L6-v2")` on CPU
- **Vector store** → ChromaDB persistent under `chroma_db/`
- **Offline** for indexing, search, and analysis (LLM only for optimize/evaluate)
- **No** cloud DBs or paid embedding APIs

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `tree-sitter` / `tiktoken` build fails | Use **Python 3.11 or 3.12**; upgrade pip; install MSVC Build Tools on Windows only if wheels are missing |
| Backend can't find `demo_repo` | Set `DEFAULT_REPO_PATH` to an absolute path, or use `../demo_repo` from `backend/` |
| Frontend "Backend offline" | Ensure uvicorn is running on port 8000 and `BACKEND_URL` is correct |
| `NVIDIA_API_KEY is not set` | Export the key in the **same** shell that starts uvicorn |
| First optimize is slow | Normal — embedding model downloads once; index is cached in `chroma_db/` |

---

## License

MIT — use freely for demos, teaching, and production cost-saving workflows.
