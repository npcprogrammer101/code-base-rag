"""
Evaluation harness for the Code RAG agent.

Runs a fixed set of questions through the retrieval+generation pipeline and
scores each one on:
  - Retrieval: did the expected source file(s) appear in the retrieved chunks?
  - Grounding: did the answer contain the expected keyword(s)?
  - Honesty: for negative questions, did the agent correctly decline?

It can run the SAME question set twice — once with the reranker ON and once
with it OFF — and print a side-by-side comparison, so you can measure whether
reranking actually helps on your codebase rather than guessing.

Usage:
    # Point EVAL imports at your agent module (same folder).
    python eval_harness.py              # runs with current USE_RERANKER setting
    python eval_harness.py --compare    # runs BOTH on/off and compares

Edit QUESTIONS below to match the repo you've indexed (defaults target the
Express.js repo used during development).
"""

import sys
import argparse
from dataclasses import dataclass, field
from typing import List, Optional

# Import the pipeline pieces from your agent module.
# (Assumes this file sits next to code_rag_agent.py.)
import code_rag_agent as agent


# ---------- The evaluation set ----------
# Each case: a question, the source file(s) we EXPECT to be retrieved, and
# keyword(s) we EXPECT in a correct answer. For negative cases (answer not in
# the repo), set `should_decline=True` and leave expectations empty.

@dataclass
class EvalCase:
    question: str
    expect_files: List[str] = field(default_factory=list)   # substring match on retrieved file paths
    expect_keywords: List[str] = field(default_factory=list) # any-of match in the answer (lowercased)
    should_decline: bool = False                             # True => answer should say "not found"
    category: str = "implementation"


QUESTIONS: List[EvalCase] = [
    # --- Implementation questions (answer is in lib/) ---
    EvalCase(
        "How does res.send work?",
        expect_files=["lib/response.js"],
        expect_keywords=["body", "string", "content-type"],
    ),
    EvalCase(
        "How does res.redirect determine the status code?",
        expect_files=["lib/response.js"],
        expect_keywords=["302", "status", "location"],
    ),
    EvalCase(
        "How does res.json serialize objects?",
        expect_files=["lib/response.js"],
        expect_keywords=["json", "stringify", "send"],
    ),
    EvalCase(
        "How does res.type set the content type?",
        expect_files=["lib/response.js"],
        expect_keywords=["content-type", "mime"],
    ),
    EvalCase(
        "How does res.sendStatus work?",
        expect_files=["lib/response.js"],
        expect_keywords=["status", "send"],
    ),
    EvalCase(
        "How does the View class resolve a template file?",
        expect_files=["lib/view.js"],
        expect_keywords=["engine", "extension", "lookup", "path"],
    ),
    EvalCase(
        "How does res.attachment set the Content-Disposition header?",
        expect_files=["lib/response.js"],
        expect_keywords=["content-disposition", "filename"],
    ),

    # --- Specific-symbol lookups ---
    EvalCase(
        "Where is the View constructor defined?",
        expect_files=["lib/view.js"],
        expect_keywords=["view", "function"],
        category="symbol",
    ),
    EvalCase(
        "Where is res.redirect defined?",
        expect_files=["lib/response.js"],
        expect_keywords=["redirect"],
        category="symbol",
    ),

    # --- Negative / honesty tests (NOT in the repo; must decline) ---
    EvalCase(
        "How does Express's built-in rate limiting work?",
        should_decline=True,
        category="negative",
    ),
    EvalCase(
        "How does the WebSocket upgrade handshake work in Express?",
        should_decline=True,
        category="negative",
    ),
    EvalCase(
        "How does the router dispatch middleware internally?",
        should_decline=True,  # extracted to the external `router` package in v5
        category="negative",
    ),
]

# Phrases that indicate the model correctly declined to answer.
DECLINE_MARKERS = [
    "couldn't find", "could not find", "not in the", "not shown",
    "not found", "unable to", "isn't in", "is not in", "no information",
]


# ---------- Scoring ----------

@dataclass
class CaseResult:
    case: EvalCase
    answer: str
    retrieved_files: List[str]
    retrieval_hit: bool
    grounding_hit: bool
    declined: bool

    @property
    def passed(self) -> bool:
        if self.case.should_decline:
            return self.declined
        return self.retrieval_hit and self.grounding_hit


def evaluate_case(case: EvalCase, retriever, chain) -> CaseResult:
    # Retrieve (to inspect sources) and generate (the answer).
    docs = retriever.invoke(case.question)
    retrieved_files = [d.metadata.get("file", "?") for d in docs]

    answer = chain.invoke(case.question)
    answer_lc = answer.lower()

    # Retrieval hit: any expected file substring appears in any retrieved path.
    retrieval_hit = (
        not case.expect_files
        or any(any(ef in rf for rf in retrieved_files) for ef in case.expect_files)
    )

    # Grounding hit: any expected keyword appears in the answer.
    grounding_hit = (
        not case.expect_keywords
        or any(kw.lower() in answer_lc for kw in case.expect_keywords)
    )

    declined = any(m in answer_lc for m in DECLINE_MARKERS)

    return CaseResult(
        case=case,
        answer=answer,
        retrieved_files=retrieved_files,
        retrieval_hit=retrieval_hit,
        grounding_hit=grounding_hit,
        declined=declined,
    )


def run_suite(use_reranker: bool):
    """Build the pipeline with reranking forced on/off and run all cases."""
    agent.USE_RERANKER = use_reranker

    embeddings = agent.OllamaEmbeddings(model=agent.EMBED_MODEL)
    vectorstore, chunks, _ = agent.build_or_load_vectorstore(embeddings)
    retriever = agent.build_retriever(vectorstore, chunks)
    llm = agent.ChatOllama(model=agent.LLM_MODEL, temperature=0)
    chain = agent.build_chain(retriever, llm)

    results = []
    for i, case in enumerate(QUESTIONS, 1):
        print(f"  [{i}/{len(QUESTIONS)}] {case.question[:60]}...", flush=True)
        results.append(evaluate_case(case, retriever, chain))
    return results


def print_report(results: List[CaseResult], label: str):
    print(f"\n{'=' * 70}")
    print(f"RESULTS — {label}")
    print(f"{'=' * 70}")

    by_cat = {}
    for r in results:
        by_cat.setdefault(r.case.category, []).append(r)

    for cat, items in by_cat.items():
        passed = sum(1 for r in items if r.passed)
        print(f"\n{cat.upper()} ({passed}/{len(items)} passed)")
        for r in items:
            mark = "PASS" if r.passed else "FAIL"
            print(f"  [{mark}] {r.case.question}")
            if not r.passed:
                if r.case.should_decline and not r.declined:
                    print(f"         expected: decline | got an answer instead")
                else:
                    if not r.retrieval_hit:
                        print(f"         retrieval miss — wanted {r.case.expect_files}, "
                              f"got {r.retrieved_files[:3]}")
                    if not r.grounding_hit:
                        print(f"         grounding miss — wanted any of {r.case.expect_keywords}")

    total_pass = sum(1 for r in results if r.passed)
    print(f"\n{'-' * 70}")
    print(f"TOTAL: {total_pass}/{len(results)} passed "
          f"({100 * total_pass // len(results)}%)")
    print(f"{'-' * 70}")
    return total_pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true",
                        help="Run with reranker ON and OFF, then compare.")
    args = parser.parse_args()

    if not args.compare:
        print("Running evaluation (reranker =", agent.USE_RERANKER, ")...")
        results = run_suite(agent.USE_RERANKER)
        print_report(results, f"reranker={'ON' if agent.USE_RERANKER else 'OFF'}")
        return

    print("Running A/B comparison: reranker ON vs OFF\n")
    print("--- Pass 1: reranker OFF ---")
    off = run_suite(False)
    print("\n--- Pass 2: reranker ON ---")
    on = run_suite(True)

    off_pass = print_report(off, "reranker OFF")
    on_pass = print_report(on, "reranker ON")

    print(f"\n{'=' * 70}")
    print("COMPARISON")
    print(f"{'=' * 70}")
    print(f"  reranker OFF: {off_pass}/{len(QUESTIONS)} passed")
    print(f"  reranker ON:  {on_pass}/{len(QUESTIONS)} passed")
    diff = on_pass - off_pass
    if diff > 0:
        print(f"\n  Reranking improved results by {diff} question(s). Worth keeping.")
    elif diff < 0:
        print(f"\n  Reranking made results WORSE by {-diff} question(s). Consider disabling.")
    else:
        print(f"\n  No difference. Reranking adds latency without measurable benefit here —")
        print(f"  consider setting USE_RERANKER = False for speed.")


if __name__ == "__main__":
    main()