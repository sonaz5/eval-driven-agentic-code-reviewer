"""
Phase 3 -- Hybrid RAG Indexing, Retrieval (BM25 + Sentence Transformers) and Reranking

Used in-process by main.py. Also stays backward compatible with
phase4_agent.py and phase5_mcpserver.py, which call `chunk_python_file()` and
`HybridIndex()` without an embedder.
"""
import ast
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Code-aware tokenizer: splits snake_case, camelCase and punctuation, so
    `get_user_name`, `getUserName` and `get user name` all match each other.
    (The old `.split()` treated `foo(bar)` as one opaque token.)"""
    return [t.lower() for t in _TOKEN_RE.findall(_CAMEL_RE.sub(" ", text))] or ["_empty"]


# --- Chunking ----------------------------------------------------------------

def chunk_source(label: str, source: str) -> list[dict]:
    """Split Python source (already in memory) into function/class chunks."""
    whole = [{"id": f"{label}:0", "file": label, "name": label,
              "type": "Module", "start_line": 1, "text": source}]
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return whole  # partial snippet: keep it searchable as one chunk

    lines = source.splitlines()
    chunks = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", start + 1)
            chunks.append({
                "id": f"{label}:{node.name}:{node.lineno}",
                "file": label,
                "name": node.name,
                "type": type(node).__name__,
                "start_line": node.lineno,
                "text": "\n".join(lines[start:end]),
            })
    return chunks or whole


def chunk_python_file(path: str) -> list[dict]:
    """Read a .py file from disk and chunk it (used by phase4 / phase5)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            source = fh.read()
    except (OSError, UnicodeDecodeError):
        return []
    return chunk_source(path, source) if source.strip() else []


# --- Reranker ----------------------------------------------------------------

class Reranker:
    """Cross-Encoder model for precision reranking of retrieved code snippets."""

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[tuple[dict, float]], top_k: int = 3) -> list[tuple[dict, float]]:
        if not candidates:
            return []
        pairs = [[query, c["text"]] for c, _ in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip([c for c, _ in candidates], scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# --- Index -------------------------------------------------------------------

class HybridIndex:
    """BM25 + dense embeddings (fused with RRF) over in-memory chunks."""

    def __init__(self, embedder=None):
        # embedder is optional so phase4/phase5 (which call HybridIndex())
        # keep working; main.py passes a shared, already-loaded instance.
        self.embedder = embedder if embedder is not None else SentenceTransformer(EMBEDDING_MODEL)
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None

    def build(self, chunks: list[dict]):
        self.chunks = chunks
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        # Normalised vectors -> cosine similarity is a single matrix product.
        self.embeddings = np.asarray(
            self.embedder.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True,
                batch_size=32, show_progress_bar=False,
            )
        )


def hybrid_search(
    index: HybridIndex,
    reranker: Reranker,
    query: str,
    retrieve_k: int = 8,
    final_k: int = 3,
) -> list[tuple[dict, float]]:
    """BM25 + dense retrieval fused via RRF, then cross-encoder reranking."""
    if not index.chunks or index.bm25 is None or index.embeddings is None:
        return []

    # Tiny corpus: nothing to rank away, skip the (slow) reranker entirely.
    if len(index.chunks) <= final_k:
        return [(c, 0.0) for c in index.chunks]

    # 1. Lexical
    bm25_scores = index.bm25.get_scores(tokenize(query))
    bm25_ranking = np.argsort(bm25_scores)[::-1]

    # 2. Dense
    q = np.asarray(
        index.embedder.encode(query, convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=False)
    )
    dense_ranking = np.argsort(index.embeddings @ q)[::-1]

    # 3. Reciprocal Rank Fusion
    k = 60
    fused: dict[int, float] = {}
    for ranking in (bm25_ranking, dense_ranking):
        for rank, idx in enumerate(ranking):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k + rank + 1)

    top = sorted(fused, key=fused.get, reverse=True)[:retrieve_k]
    candidates = [(index.chunks[i], fused[i]) for i in top]

    # 4. Cross-encoder rerank
    return reranker.rerank(query, candidates, top_k=final_k)