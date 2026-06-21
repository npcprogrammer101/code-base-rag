# Code RAG Agent

A fully local, **100% free** Retrieval-Augmented Generation (RAG) agent that answers questions about a codebase — running entirely on your own machine with no API keys and no usage limits.

Point it at a repository and ask how the code works. It retrieves the most relevant code using an advanced pipeline (language-aware chunking → hybrid search → source-preferring filtering → optional reranking) and answers with a local language model, citing the files it drew from.

---

## Why this exists

A naive RAG pipeline that works fine on prose falls apart on code. Code breaks the usual assumptions in specific ways, and this project addresses each one:

- **Character-based chunking slices through functions.** Splitting code every N characters separates a function's signature from its body. This agent uses *language-aware* chunking so functions and classes stay intact.
- **Vector search misses exact identifiers.** Asking "where is `X` defined" is a keyword problem, not a semantic one. This agent combines vector search with **BM25 keyword search** so both conceptual and literal-match queries work.
- **Tests crowd out implementation.** Test files often resemble a natural-language question more closely than the implementation does, so they dominate retrieval. This agent **tags and down-weights tests** so the actual implementation surfaces, without discarding tests entirely.
- **Relevant code can still rank just below the cutoff.** A method's implementation body uses mechanical vocabulary that doesn't lexically match a plain-English question. An **optional cross-encoder reranker** can re-score candidates jointly with the query (see the note on reranking below).

---

## How it works

```
Repo → Load (filtered) → Language-aware chunk → Embed → Chroma store
                                                              │
Question ─────────────────────────────────────────────────────┤
                                                              ▼
         Hybrid search (vector + BM25)  →  fetch ~50 candidates
                                                              │
         Source-preferring filter  →  promote implementation over tests
                                                              │
         Reranker (optional, FlashRank)  →  keep top K
                                                              ▼
                              Local LLM  →  grounded, cited answer
```

The retrieval pipeline runs in stages:

1. **Hybrid search** — vector similarity (semantic) and BM25 (keyword) retrieve a wide candidate pool, combined via an ensemble retriever.
2. **Source-preferring filter** — each chunk is tagged as test or implementation from its file path; implementation chunks are promoted while a capped number of test chunks remain available.
3. **Reranking (optional)** — a cross-encoder re-scores candidates against the query. Disabled by default after evaluation showed no measurable benefit on a single medium-sized repo (see below); toggle it on for large, noisy codebases.

Each stage degrades gracefully: if the reranker isn't installed it falls back to hybrid search, and if BM25 chunks aren't available it falls back to vector search.

---

## A note on reranking

This project includes a reranking stage but **ships with it disabled** (`USE_RERANKER = False`), and that decision was made by measurement, not guesswork.

The included evaluation harness was run with reranking on and off across a fixed question set. The result: **identical pass rates** — reranking reordered chunks within an already-good candidate pool but changed no outcomes, while adding latency to every query. On a single medium-sized repository, hybrid search plus source-preferring filtering already surfaces the right code.

Reranking is kept as a toggleable option because it is expected to help on large, noisy codebases where the candidate pool contains many near-duplicates. When enabled, it uses **FlashRank** (a fast, ONNX-based reranker). The `mixedbread-ai/mxbai-rerank` model is wired in as a fallback but is not recommended via this path, as it loads with a randomly initialized scoring head that produces meaningless scores.

---

## Tech stack

| Component        | Tool                                                       |
| ---------------- | ---------------------------------------------------------- |
| Orchestration    | [LangChain](https://www.langchain.com/)                    |
| LLM              | `llama3.1:8b` via [Ollama](https://ollama.com)             |
| Embeddings       | `nomic-embed-text` via Ollama                              |
| Vector store     | [Chroma](https://www.trychroma.com/) (local, persistent)   |
| Keyword search   | BM25 (`rank_bm25`)                                         |
| Reranker (opt.)  | FlashRank via [rerankers](https://github.com/AnswerDotAI/rerankers) |
| Interface        | [rich](https://github.com/Textualize/rich) + [prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) |

---

## Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com)** installed and running

---

## Installation

**1. Clone and enter the project**

```bash
git clone https://github.com/npcprogrammer101/code-base-rag.git
cd code-base-rag
```

**2. Set up a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install langchain langchain-community langchain-classic langchain-chroma \
    langchain-ollama rich prompt_toolkit rank_bm25
```

Reranking is off by default. To experiment with it, also install:

```bash
pip install "rerankers[flashrank]"
```

**4. Pull the Ollama models**

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

---

## Usage

**1. Point it at a codebase**

Clone or copy the repository you want to index into the project, then set the path at the top of the script:

```python
REPO_PATH = "./target_repo"
```

**2. Run the agent**

```bash
python code_rag_agent.py
```

On the **first run** it indexes the codebase (chunking, embedding in batches). On later runs it loads the saved store instantly.

**3. Ask questions**

```
You › How does request routing work?
You › Where is the Response class defined?
```

---

## Commands

| Command     | Description                                            |
| ----------- | ----------------------------------------------------- |
| `/help`     | Show the list of commands                             |
| `/sources`  | Show the code chunks retrieved for your last question |
| `/stats`    | Show how many files and chunks were indexed           |
| `/clear`    | Clear the screen                                       |
| `/quit`     | Exit the agent                                         |

The `/sources` command is especially useful for debugging retrieval quality — it shows exactly which files and chunks the model was given, with their paths.

---

## Evaluation

The project includes an evaluation harness (`eval_harness.py`) that runs a fixed question set through the pipeline and scores each question on:

- **Retrieval** — did the expected source file appear in the retrieved chunks?
- **Grounding** — did the answer contain the expected content?
- **Honesty** — for questions whose answers aren't in the repo, did the agent correctly decline instead of hallucinating?

Run it against the current settings:

```bash
python eval_harness.py
```

Or compare retrieval quality with reranking on vs off:

```bash
python eval_harness.py --compare
```

On the Express.js repository used during development, the pipeline scored **11/12 (91%)**, with reranking making no difference to the outcome.

Edit the `QUESTIONS` list in `eval_harness.py` to match whichever repository you index.

---

## Configuration

Key settings live at the top of `code_rag_agent.py`:

```python
REPO_PATH         = "./target_repo"   # codebase to index
EMBED_MODEL       = "nomic-embed-text"# local embeddings
LLM_MODEL         = "llama3.1:8b"     # local LLM
K                 = 8                  # chunks sent to the LLM
RERANK_CANDIDATES = 50                 # pool size before reranking
USE_RERANKER      = False              # reranking off by default (see note above)
CHUNK_SIZE        = 2800               # characters per chunk
CHUNK_OVERLAP     = 400                # overlap between chunks
```

**Tuning notes:**

- **`USE_RERANKER`** — off by default. Turn on for large, noisy codebases; measure with the eval harness before assuming it helps.
- **`RERANK_CANDIDATES`** — the candidate pool size for the source-preferring filter (and the reranker, if enabled). A wider pool surfaces lower-ranked chunks at the cost of speed.
- **`CHUNK_SIZE`** — large enough to keep a whole method plus its doc-comment together. Lower it for finer-grained retrieval, raise it for longer functions.
- **Changing chunk settings or the embedding model requires rebuilding** the store: delete `chroma_db/` and re-run.

```bash
rm -rf ./chroma_db
```

---

## What gets indexed

The loader skips junk aggressively — dependency directories (`node_modules`, `vendor`, `site-packages`), build output (`dist`, `build`, `target`), version control (`.git`), and changelog-style prose files. Files over 500 KB (usually generated or minified) are skipped.

Source files are chunked with a language-aware splitter that respects code structure, across roughly 20 languages including Python, JavaScript, TypeScript, Java, Go, Rust, C/C++, Ruby, and more. Config and data files (YAML, JSON, etc.) are indexed as plain text. Test files are indexed but down-weighted so implementation surfaces first.

---

## Known limitations

- **Method/doc-comment chunk splits.** A long method whose doc-comment and body land in separate chunks can be hard to retrieve in full, since the comment matches a natural-language query better than the dense implementation does. AST-based chunking (on the roadmap) would address this.
- **Grounding gaps for extracted dependencies.** If functionality lives in a dependency rather than the indexed repo (e.g. Express 5 moved its router into a separate package), the model may answer from general knowledge instead of declining. The agent reliably declines on clearly foreign topics, but can over-reach on ones that *sound* like core functionality.

---

## Troubleshooting

**Indexing fails with a "broken pipe" error.** The embedding server received too large a batch. Embedding happens in batches of 100 to avoid this; if it still occurs, lower the batch size in `build_or_load_vectorstore`.

**`Collection expecting embedding with dimension of X, got Y`.** You changed the embedding model but kept the old store. Delete `chroma_db/` and re-index.

**An answer describes code that isn't shown / is wrong.** Use `/sources` to see what was retrieved. If the relevant file is missing, raise `RERANK_CANDIDATES` or `CHUNK_SIZE`. If it's present but the answer ignored it, the model may be leaning on its own knowledge.

**`Error: ... Is Ollama running?`** Start Ollama (`ollama serve`) or open the app.

---

## How "free" works here

Every model runs locally through Ollama — no API keys, no usage limits, and your code never leaves your machine. The only costs are your own hardware resources (RAM, disk, compute time).

---

## Roadmap

- **AST-based chunking** — parse the syntax tree for precise function/class boundaries, keeping each method's doc-comment and body together.
- **Dependency indexing** — selectively index key packages from `node_modules` / site-packages, since modern codebases often hide critical logic in dependencies.
- **Stricter grounding prompt** — reduce over-reach on questions about functionality that lives in dependencies.

---

## License

[APACHE 2.0](./LICENSE)