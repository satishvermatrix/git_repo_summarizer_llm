# GitHub Repository Summarizer API

A simple API service that takes a GitHub repository URL and returns a human-readable summary of the project: what it does, what technologies are used, and how it's structured. Uses the Nebius Token Factory LLM API for summarization.

## Requirements

- Python 3.10+
- Nebius Token Factory API key ([sign up](https://tokenfactory.nebius.com) for $1 free credits)

## Setup

### 1. Clone or extract the project

```bash
cd nebuis
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set the Nebius API key

Create a `.env` file in the project root:

```bash
cp .env.example .env
# Edit .env and add your API key
```

Or set the environment variable directly:

```bash
export NEBIUS_API_KEY="your-api-key-here"
```

Get your API key from [Nebius Token Factory](https://tokenfactory.nebius.com) after signing up. You must add billing details to receive the free credits, but no top-up is required.

### 5. Start the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The server will start at `http://localhost:8000`.

## Usage

### Summarize a repository

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"github_url": "https://github.com/psf/requests"}'
```

### Example response

```json
{
  "summary": "**Requests** is a popular Python library for making HTTP requests...",
  "technologies": ["Python", "urllib3", "certifi"],
  "structure": "The project follows a standard Python package layout with the main source code in `src/requests/`, tests in `tests/`, and documentation in `docs/`."
}
```

### API documentation

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Model choice

**Model:** `meta-llama/Llama-3.3-70B-Instruct`

Llama 3.3 70B offers strong reasoning and summarization quality with a 128k token context window. It handles the mix of structured repository content (directory trees, config files, code snippets) well and produces coherent, well-formatted JSON output. The model is available on Nebius Token Factory and fits within the free credit allowance for typical usage.

## Repository processing approach

### What we include

1. **Directory structure** — A tree view of all non-ignored files. Gives the LLM an overview of project layout.
2. **High-priority files** (full content, up to ~8k chars each):
   - README files (README.md, README, etc.)
   - Dependency manifests: package.json, pyproject.toml, requirements.txt, setup.py, Cargo.toml, go.mod, etc.
3. **Config files** — Dockerfile, tsconfig.json, vite.config, etc. that reveal the tech stack.
4. **Source code** — Sample of key source files (Python, JS/TS, Go, Rust, etc.), prioritized after docs and config.

### What we skip

- **Directories:** `node_modules`, `.git`, `__pycache__`, `venv`, `dist`, `build`, `target`, `.next`, etc.
- **Lock files:** `package-lock.json`, `yarn.lock`, `Cargo.lock`, `go.sum` — large and low signal.
- **Binary files:** Images, fonts, compiled artifacts (.pyc, .so, .dll, etc.).
- **Very large files:** Truncated or skipped if >100KB.

### Context management

- Total repo content is capped at ~80k characters (~20k tokens) to stay within the model’s context.
- Files are sorted by priority; we fill the budget with the most informative content first.
- Individual files are truncated at ~8k characters when needed.
- The directory tree is limited to 500 lines to keep the overview compact.
