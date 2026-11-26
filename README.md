# SCRATCH AGENT REPOPILOT

**RepoPilot** is a locally hosted AI coding agent that reads a Git repository, understands its structure, and applies code changes from natural-language instructions. It combines semantic retrieval (RAG), import-level dependency analysis, and a LangGraph workflow behind a minimal Flask web UI with live streaming output.

**Author:** Satyam Singh

---

## Overview

Given a prompt such as *"Add a health-check endpoint to the API"*, RepoPilot:

1. Loads every tracked file and recent commit history from the target repository.
2. Builds a vector index over code chunks and a dependency graph over Python imports.
3. Retrieves the most relevant code, expands context with graph neighbours, and asks an LLM for a structured edit plan.
4. Rewrites or creates files according to the plan.
5. Commits the result on a new feature branch.

The entire pipeline runs on your machine. Only embedding and chat requests go to Together AI.

---

## Architecture

```mermaid
flowchart LR
    UI["Flask UI\n(SSE stream)"] -->|POST /execute| Agent
    Agent --> Load["load_context"]
    Load --> Index["build_index"]
    Index --> Plan["retrieve_and_plan"]
    Plan --> Edit["edit_files"]
    Edit --> Commit["commit"]

    subgraph retrieval ["Context layer"]
        VI["CodeIndex\n(vector search)"]
        DG["DependencyGraph\n(AST imports)"]
    end

    Index --> VI
    Index --> DG
    Plan --> VI
    Plan --> DG
    Plan --> LLM["Together AI\nMixtral-8x7B"]
    Edit --> LLM
```

### Component map

| Module | Role |
|--------|------|
| `ui_server.py` | HTTP API and Server-Sent Events front end |
| `agent.py` | LangGraph workflow — orchestrates all pipeline stages |
| `indexer.py` | Chunking, embedding, and cosine-similarity retrieval |
| `dependency_graph.py` | AST-based import graph for context expansion |
| `templates/index.html` | Single-page prompt interface |

---

## Workflow stages

### 1. Load context (`load_context`)

- Reads all Git-tracked files via GitPython.
- Collects the five most recent commit messages for additional grounding.
- Skips binary or unreadable files gracefully.

### 2. Build index (`build_index`)

**Vector index (`CodeIndex`)**

- Splits each file into overlapping 50-line windows (10-line overlap).
- Embeds chunks with `BAAI/bge-base-en-v1.5` through Together AI.
- Stores L2-normalized vectors in an in-memory NumPy matrix for fast cosine search.

**Dependency graph (`DependencyGraph`)**

- Parses Python files with the `ast` module.
- Resolves `import` / `from … import` statements to repo-relative paths.
- Builds a directed NetworkX graph where edge `A → B` means *file A imports file B*.

### 3. Retrieve and plan (`retrieve_and_plan`)

- Runs top-k similarity search against the prompt.
- Collapses chunk hits into a ranked file list (default: top 5 files).
- Expands that list with direct graph neighbours (dependencies and dependents).
- Sends retrieved code, candidate files, and recent commits to Mixtral-8x7B.
- Expects a JSON array of `{ "file": "...", "action": "..." }` objects.

### 4. Edit files (`edit_files`)

- For each planned file, asks the LLM to return the full updated content.
- Supports both modification and creation of `.py`, `.js`, `.jsx`, `.ts`, and `.tsx` files.
- Skips entries where the model returns `NO_CHANGE` or empty output.

### 5. Commit (`commit`)

- Creates a branch named `repopilot/<8-char-id>`.
- Writes modified files to disk, stages them, and commits with a standard message.

---

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the web UI |
| `POST` | `/execute` | Starts the agent. Body: `{ "prompt": "...", "repo_path": "..." }` |
| `GET` | `/stream` | SSE stream of live progress (`output`, `heartbeat`, `done` events) |

If `repo_path` is omitted from the request, the server falls back to `TARGET_REPO_PATH` from the environment.

---

## Setup

### Prerequisites

- Python 3.10+
- Git installed and available on `PATH`
- A [Together AI](https://www.together.ai/) API key

### Install

```bash
git clone <your-repo-url>
cd repopilot
pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root:

```env
TOGETHER_API_KEY=your_together_api_key
TARGET_REPO_PATH=/absolute/path/to/repo/you/want/to/edit
```

### Run

```bash
python ui_server.py
```

Open [http://localhost:5000](http://localhost:5000), enter a prompt, and watch progress stream in the output panel.

---

## Configuration reference

| Variable | Required | Description |
|----------|----------|-------------|
| `TOGETHER_API_KEY` | Yes | Together AI credentials for embeddings and chat |
| `TARGET_REPO_PATH` | No* | Default repository path when not sent in `/execute` |

\*Either set this variable or pass `repo_path` in each request.

### Tunable defaults (in code)

| Parameter | Location | Default |
|-----------|----------|---------|
| Chunk size | `indexer.py` | 50 lines |
| Chunk overlap | `indexer.py` | 10 lines |
| Retrieval top-k | `agent.py` | 8 chunks → 5 files |
| Chat model | `agent.py` | `mistralai/Mixtral-8x7B-Instruct-v0.1` |
| Embedding model | `indexer.py` | `BAAI/bge-base-en-v1.5` |

---

## Tech stack

- **Orchestration:** LangGraph
- **LLM & embeddings:** Together AI (Mixtral-8x7B, BGE-base-en-v1.5)
- **Vector search:** NumPy (cosine similarity)
- **Graph analysis:** NetworkX + Python AST
- **Version control:** GitPython
- **Web layer:** Flask, Flask-CORS, Server-Sent Events

---

## Project layout

```
repopilot/
├── agent.py              # LangGraph workflow and LLM calls
├── indexer.py            # Semantic code indexer
├── dependency_graph.py   # Import dependency graph
├── ui_server.py          # Flask server and SSE streaming
├── templates/
│   └── index.html        # Web UI
├── requirements.txt
└── README.md
```

---

## Limitations

- Dependency analysis covers Python imports only; JS/TS import graphs are not built.
- The vector index is rebuilt on every request (no persistent cache).
- Edits are applied file-by-file without cross-file consistency checks.
- The agent creates a new branch and commits locally; it does not push to a remote.

---

## License

MIT — see repository license file for details.

---

Built by **Satyam Singh**.
