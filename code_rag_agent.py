"""
Code RAG Agent — fully local, runs over a multi-language codebase.

Walks a code repository, chunks each file with a LANGUAGE-AWARE splitter
(so functions/classes stay intact), attaches file-path + language metadata,
embeds into a local Chroma store, and answers questions about the code
via a local Ollama LLM. Polished CLI with streaming + source inspection.

This is the BASELINE (steps 1-2): proper code loading + syntax-aware
chunking + metadata. Hybrid search and reranking are planned next steps.

Requirements:
    pip install langchain langchain-community langchain-chroma \
        langchain-ollama rich prompt_toolkit

    Install Ollama from https://ollama.com, then:
        ollama pull llama3.1:8b
        ollama pull nomic-embed-text
"""

import os
import sys
import logging
from pathlib import Path

# Silence per-request HTTP logging from httpx (used by the Ollama client),
# which otherwise clutters the CLI with "HTTP Request: POST ..." lines.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Hybrid search: vector (Chroma) + keyword (BM25), combined via EnsembleRetriever.
# Import paths are for LangChain 1.x.
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
import json

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.live import Live
from rich.spinner import Spinner
from rich.text import Text
from rich.rule import Rule

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.styles import Style as PTStyle

# ---- Config ----
REPO_PATH = "./examples/express"        # <-- point this at the codebase to index
DB_DIR = "./chroma_db"             # where the vector store persists
EMBED_MODEL = "nomic-embed-text"   # local, free embeddings
LLM_MODEL = "llama3.1:8b"          # local, free LLM via Ollama
K = 8                              # final chunks sent to the LLM after reranking
RERANK_CANDIDATES = 50             # how many candidates to fetch before reranking
USE_RERANKER = True                # set False to skip reranking (faster, lower quality)
# Reranking uses FlashRank by default (fast, ONNX, reliable). RERANK_MODEL is
# only the FALLBACK model, tried if FlashRank can't load. It's left as mxbai
# but note mxbai-via-rerankers has a broken score head, so FlashRank is primary.
RERANK_MODEL = "mixedbread-ai/mxbai-rerank-base-v2"  # fallback reranker only
CHUNK_SIZE = 2800                  # characters per chunk (large enough to keep
                                   # a whole method + its doc-comment together)
CHUNK_OVERLAP = 400                # overlap between chunks

console = Console()

# Map file extensions -> LangChain Language (for syntax-aware splitting).
# Extensions not listed here fall back to a plain text splitter.
EXT_TO_LANGUAGE = {
    ".py": Language.PYTHON,
    ".js": Language.JS, ".jsx": Language.JS, ".mjs": Language.JS,
    ".ts": Language.TS, ".tsx": Language.TS,
    ".java": Language.JAVA,
    ".c": Language.C, ".h": Language.C,
    ".cpp": Language.CPP, ".cc": Language.CPP, ".hpp": Language.CPP,
    ".cs": Language.CSHARP,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".rb": Language.RUBY,
    ".php": Language.PHP,
    ".swift": Language.SWIFT,
    ".kt": Language.KOTLIN,
    ".scala": Language.SCALA,
    ".lua": Language.LUA,
    ".pl": Language.PERL,
    ".r": Language.R,
    ".ex": Language.ELIXIR, ".exs": Language.ELIXIR,
    ".html": Language.HTML,
    ".md": Language.MARKDOWN,
    ".proto": Language.PROTO,
    ".sol": Language.SOL,
}

# Extensions we DO index as plain text (no language grammar, but still useful).
PLAIN_TEXT_EXTS = {
    ".txt", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg",
    ".sh", ".bash", ".env.example", ".sql", ".css", ".scss",
    ".xml", ".gradle", ".dockerfile",
}

# Directories to skip entirely — the difference between 500 files and 50,000.
SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".idea",
    ".vscode", "dist", "build", "target", "out", ".next", ".cache",
    "vendor", "coverage", ".pytest_cache", ".mypy_cache", "site-packages",
    ".gradle", "bin", "obj",
}

# Specific filenames to skip — changelogs and history files are prose that
# matches natural-language questions and crowds out actual implementation.
SKIP_FILENAMES = {
    "history.md", "changelog.md", "changes.md", "authors", "contributors.md",
}

# Files too big are usually generated/minified — skip them.
MAX_FILE_BYTES = 500_000

# Slash-commands available in the session
COMMANDS = {
    "/help": "Show this help message",
    "/sources": "Show the code chunks retrieved for your last question",
    "/stats": "Show how many files/chunks were indexed",
    "/clear": "Clear the screen",
    "/quit": "Exit the agent",
}


# ---------- Loading & chunking ----------

# Path fragments that indicate a file is a test/spec rather than implementation.
TEST_PATH_MARKERS = ("test", "tests", "spec", "specs", "__tests__", "e2e")


def is_test_path(rel_path):
    """True if the file path looks like a test/spec file rather than source."""
    lowered = rel_path.lower().replace("\\", "/")
    parts = lowered.split("/")
    # A directory named like a test dir, or a filename containing .test./.spec.
    if any(p in TEST_PATH_MARKERS for p in parts):
        return True
    name = parts[-1]
    return ".test." in name or ".spec." in name or name.startswith("test_")


def iter_code_files(repo_path):
    """Yield indexable files under repo_path, skipping junk directories."""
    repo = Path(repo_path)
    for path in repo.rglob("*"):
        if not path.is_file():
            continue
        # Skip if any parent directory is in the skip list
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        # Skip changelog/history-style prose files
        if path.name.lower() in SKIP_FILENAMES:
            continue
        ext = path.suffix.lower()
        if ext in EXT_TO_LANGUAGE or ext in PLAIN_TEXT_EXTS:
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield path, ext


def load_and_chunk(repo_path):
    """Read each file and split it with the right language-aware splitter.
    Returns (chunks, file_count)."""
    all_chunks = []
    file_count = 0

    for path, ext in iter_code_files(repo_path):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not text.strip():
            continue

        rel = str(path.relative_to(repo_path))
        file_is_test = is_test_path(rel)

        # Choose the splitter: language-aware if we have a grammar, else plain.
        lang = EXT_TO_LANGUAGE.get(ext)
        if lang is not None:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lang,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            lang_name = lang.value
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            lang_name = "text"

        pieces = splitter.split_text(text)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "file": rel,
                        "language": lang_name,
                        "chunk": i,
                        "is_test": file_is_test,
                    },
                )
            )
        file_count += 1

    return all_chunks, file_count


# ---------- Vector store + hybrid retrieval ----------

CHUNKS_FILE = os.path.join(DB_DIR, "chunks.json")


def _save_chunks(chunks):
    """Persist chunk text + metadata so BM25 can be rebuilt on later runs
    without re-reading the whole repo."""
    data = [{"text": c.page_content, "metadata": c.metadata} for c in chunks]
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _load_chunks():
    """Load persisted chunks back into Documents for BM25."""
    if not os.path.exists(CHUNKS_FILE):
        return None
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return [Document(page_content=d["text"], metadata=d["metadata"]) for d in data]


def build_or_load_vectorstore(embeddings):
    """Build the store from the repo on first run; load it after.
    Returns (store, chunks, stats). chunks are needed for BM25."""
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        console.print("[dim]Loading existing vector store...[/dim]")
        store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        chunks = _load_chunks()  # may be None if built before this feature
        return store, chunks, None

    console.print("[yellow]Indexing codebase (first run)...[/yellow]")
    if not os.path.isdir(REPO_PATH):
        console.print(f"[red]Repo not found at '{REPO_PATH}'. Edit REPO_PATH at the top of the file.[/red]")
        sys.exit(1)

    chunks, file_count = load_and_chunk(REPO_PATH)
    if not chunks:
        console.print("[red]No indexable code files found. Check REPO_PATH and SKIP_DIRS.[/red]")
        sys.exit(1)

    console.print(f"[dim]Indexed {file_count} files into {len(chunks)} chunks.[/dim]")

    # Create an empty store, then add chunks in batches to avoid
    # overwhelming Ollama's embedding server with one huge request.
    store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    BATCH = 100
    total = len(chunks)
    for i in range(0, total, BATCH):
        batch = chunks[i:i + BATCH]
        store.add_documents(batch)
        console.print(f"[dim]  embedded {min(i + BATCH, total)}/{total} chunks[/dim]")

    # Save chunks so BM25 can be rebuilt on future runs without re-indexing.
    _save_chunks(chunks)

    return store, chunks, {"files": file_count, "chunks": total}


from langchain_core.retrievers import BaseRetriever
from typing import List, Optional, Any
from pydantic import Field


class SourcePreferringRetriever(BaseRetriever):
    """Wraps a base retriever and re-orders results to PREFER implementation
    (source) chunks over test chunks — without excluding tests entirely.

    This solves the two failure modes seen in testing:
    - Excluding tests loses the only relevant content for some questions.
    - Keeping tests un-weighted lets them flood out implementation.

    Returns up to `n` chunks (more than the final K, so the reranker that runs
    after this still has a rich candidate pool), source-first with tests capped.
    """
    base: BaseRetriever = Field(...)
    n: int = Field(default=30)
    max_tests: int = Field(default=8)

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        try:
            docs = self.base.invoke(query)
        except Exception:
            docs = self.base.get_relevant_documents(query)

        source_docs = [d for d in docs if not d.metadata.get("is_test", False)]
        test_docs = [d for d in docs if d.metadata.get("is_test", False)]

        result = source_docs[: self.n]
        remaining = self.n - len(result)
        if remaining > 0:
            result += test_docs[: min(remaining, self.max_tests)]
        return result


class RerankingRetriever(BaseRetriever):
    """Final retrieval stage. Takes a wide candidate pool from `base`, then
    uses a cross-encoder reranker (mxbai-rerank-v2) to score each candidate
    JOINTLY against the query and returns the top `k`.

    This rescues chunks that are genuinely relevant but rank low on embedding
    similarity because their vocabulary doesn't lexically match the question
    (e.g. a method's implementation body vs. a natural-language query). The
    cross-encoder reads query+chunk together, so it judges relevance far more
    finely than vector or keyword similarity alone."""
    base: BaseRetriever = Field(...)
    k: int = Field(default=8)
    reranker: Any = Field(default=None)

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        candidates = self.base.invoke(query)
        if not candidates:
            return []
        if self.reranker is None:
            return candidates[: self.k]

        docs_text = [d.page_content for d in candidates]
        # The `rerankers` library: rank(query, docs) -> RankedResults.
        # Each result exposes the original index via `doc_id`.
        ranked = self.reranker.rank(query=query, docs=docs_text)

        reranked = []
        # top_k() returns the best results in ranked order.
        try:
            top = ranked.top_k(self.k)
        except Exception:
            top = getattr(ranked, "results", ranked)[: self.k]

        for r in top:
            # In `rerankers`, each Result wraps a Document carrying doc_id,
            # which is the original index we passed in. Handle both the
            # result-level and document-level locations across versions.
            idx = getattr(r, "doc_id", None)
            if idx is None:
                doc = getattr(r, "document", None)
                idx = getattr(doc, "doc_id", None)
            if isinstance(idx, int) and 0 <= idx < len(candidates):
                reranked.append(candidates[idx])
        return reranked or candidates[: self.k]


def _load_reranker():
    """Load a cross-encoder reranker via the `rerankers` unified library.
    Tries FlashRank first — a purpose-built ONNX reranker that's fast on
    CPU/Mac and has intact scoring weights. Falls back to the mxbai model if
    FlashRank is unavailable. (mxbai loaded via `rerankers` has a known issue:
    it maps to a Qwen2ForSequenceClassification with a randomly initialized
    score head, producing meaningless scores — so it's the fallback, not the
    default.) Returns None if no reranker loads, so the agent degrades to
    hybrid-only retrieval."""
    if not USE_RERANKER:
        return None

    try:
        from rerankers import Reranker
    except ImportError:
        console.print("[yellow]`rerankers` not installed — skipping reranking. "
                      "Install with: pip install \"rerankers[transformers]\"[/yellow]")
        return None

    # FlashRank first: it's a purpose-built reranker (ONNX), fast on CPU/Mac,
    # and avoids the broken-score-head problem that mxbai-via-rerankers hits
    # (mxbai loads as a Qwen2ForSequenceClassification with a randomly
    # initialized score head, producing meaningless relevance scores).
    attempts = [
        ("flashrank", {}),
        (RERANK_MODEL, {"model_type": "cross-encoder"}),
    ]
    for model_name, kwargs in attempts:
        try:
            console.print(f"[dim]Loading reranker ({model_name})... "
                          "first run downloads the model.[/dim]")
            return Reranker(model_name, **kwargs)
        except Exception as e:
            console.print(f"[yellow]Reranker '{model_name}' failed to load ({e}).[/yellow]")

    console.print("[yellow]No reranker available — using hybrid retrieval only.[/yellow]")
    return None


def build_retriever(vectorstore, chunks):
    """Full retrieval pipeline:
      1. Hybrid search (vector + BM25) over-fetches a wide candidate pool.
      2. Source-preferring filter promotes implementation over tests.
      3. Cross-encoder reranker (mxbai) re-scores and keeps the top K.
    Each stage degrades gracefully if its inputs aren't available."""
    fetch_k = RERANK_CANDIDATES
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": fetch_k})

    if not chunks:
        console.print("[dim]No saved chunks for BM25 — using vector search only. "
                      "Delete ./chroma_db and re-index to enable hybrid search.[/dim]")
        base = vector_retriever
    else:
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = fetch_k
        base = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
        )

    # Stage 2: prefer source over tests, passing a wide pool to the reranker.
    source_preferring = SourcePreferringRetriever(
        base=base, n=RERANK_CANDIDATES, max_tests=8
    )

    # Stage 3: rerank the candidate pool down to the final K.
    reranker = _load_reranker()
    return RerankingRetriever(base=source_preferring, k=K, reranker=reranker)


def format_docs(docs):
    """Format retrieved chunks with their file path so the model can cite them."""
    blocks = []
    for d in docs:
        header = f"# File: {d.metadata.get('file', '?')} ({d.metadata.get('language', '?')})"
        blocks.append(f"{header}\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def build_chain(retriever, llm):
    prompt = ChatPromptTemplate.from_template(
        """You are a senior engineer answering questions about a codebase.
Use ONLY the code context below to answer. Each block is prefixed with its
file path. When you reference code, cite the file path it came from. If the
answer is not in the context, say "I couldn't find that in the indexed code."
Do not invent functions, files, or behavior that isn't shown.

Code context:
{context}

Question: {question}

Answer:"""
    )
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


# ---------- CLI helpers ----------

def print_banner():
    title = Text("Code RAG Agent", style="bold cyan")
    subtitle = Text(f"\nIndexed repo: {os.path.abspath(REPO_PATH)}", style="dim")
    hint = Text("\nType /help for commands, /quit to exit.", style="dim italic")
    console.print(Panel(Text.assemble(title, subtitle, hint), border_style="cyan", padding=(1, 2)))


def print_help():
    console.print(Rule("[bold]Commands[/bold]", style="cyan"))
    for cmd, desc in COMMANDS.items():
        console.print(f"  [bold cyan]{cmd:<10}[/bold cyan] [dim]{desc}[/dim]")
    console.print(Rule(style="cyan"))


def show_sources(docs):
    if not docs:
        console.print("[dim]No sources yet — ask a question first.[/dim]")
        return
    console.print(Rule("[bold]Retrieved code chunks[/bold]", style="magenta"))
    for i, d in enumerate(docs):
        f = d.metadata.get("file", "?")
        lang = d.metadata.get("language", "?")
        preview = d.page_content.strip()[:300]
        console.print(
            Panel(
                f"[dim]{preview}[/dim]",
                title=f"[magenta]{i + 1}. {f} · {lang}[/magenta]",
                border_style="magenta",
                padding=(0, 1),
            )
        )


def stream_answer(chain, question):
    """Stream the answer inside a single live-updating panel, then finalize
    it as formatted markdown. Only one rendering is ever shown."""
    collected = ""

    def render(content, done=False):
        # While streaming, show plain text (markdown mid-stream renders badly);
        # once complete, render the finished answer as markdown.
        body = Markdown(content) if done else Text(content, style="white")
        return Panel(body, title="[green]Agent[/green]",
                     border_style="green", padding=(1, 2))

    # Start with a thinking spinner, then swap to the streaming panel.
    spinner = Spinner("dots", text=" Thinking...", style="cyan")
    with Live(spinner, console=console, refresh_per_second=12) as live:
        for chunk in chain.stream(question):
            collected += chunk
            live.update(render(collected))
        # Final update: re-render the completed answer as markdown in place.
        live.update(render(collected, done=True))

    return collected


# ---------- main ----------

def main():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore, chunks, stats = build_or_load_vectorstore(embeddings)
    retriever = build_retriever(vectorstore, chunks)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    chain = build_chain(retriever, llm)

    console.clear()
    print_banner()

    completer = WordCompleter(list(COMMANDS.keys()), sentence=True)
    session = PromptSession(
        history=InMemoryHistory(),
        completer=completer,
        style=PTStyle.from_dict({"prompt": "bold ansicyan"}),
    )

    last_sources = []

    while True:
        try:
            question = session.prompt("\nYou › ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not question:
            continue

        if question.startswith("/"):
            cmd = question.lower().split()[0]
            if cmd in {"/quit", "/exit", "/q"}:
                console.print("[dim]Goodbye.[/dim]")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/clear":
                console.clear()
                print_banner()
            elif cmd == "/stats":
                if stats:
                    console.print(f"[cyan]Files:[/cyan] {stats['files']}   "
                                  f"[cyan]Chunks:[/cyan] {stats['chunks']}")
                else:
                    console.print("[dim]Loaded an existing store — "
                                  "delete ./chroma_db and rerun to see fresh stats.[/dim]")
            elif cmd == "/sources":
                show_sources(last_sources)
            else:
                console.print(f"[red]Unknown command:[/red] {cmd}  [dim](try /help)[/dim]")
            continue

        last_sources = retriever.invoke(question)
        try:
            stream_answer(chain, question)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            console.print("[dim]Is Ollama running? Try `ollama serve` in another terminal.[/dim]")


if __name__ == "__main__":
    main()