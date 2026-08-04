"""Semantic code indexer for retrieval-augmented editing.

Splits tracked files into overlapping line windows, embeds them via Together AI,
and exposes cosine-similarity search over an in-memory, L2-normalized vector matrix.
"""

import numpy as np
from langchain_together import TogetherEmbeddings

EMBED_MODEL = "BAAI/bge-base-en-v1.5"


class CodeIndex:
    """A tiny in-memory vector store over code chunks.

    build()  -> chunk every file, embed the chunks, store normalized vectors
    search() -> embed a query and return the top-k most similar chunks
    """

    def __init__(self, chunk_lines: int = 50, overlap: int = 10, model: str = EMBED_MODEL):
        self.chunk_lines = chunk_lines
        self.overlap = overlap
        self.embeddings = TogetherEmbeddings(model=model)
        self.chunks: list[dict] = []      # {path, start, end, text}
        self._matrix: np.ndarray | None = None  # (n_chunks, dim), L2-normalized

    def _chunk_file(self, path: str, content: str) -> None:
        """Split a file into overlapping line windows so retrieval is passage-level."""
        lines = content.splitlines()
        if not lines:
            return
        step = max(1, self.chunk_lines - self.overlap)
        for start in range(0, len(lines), step):
            window = lines[start:start + self.chunk_lines]
            text = "\n".join(window)
            if text.strip():
                self.chunks.append({
                    "path": path,
                    "start": start + 1,
                    "end": start + len(window),
                    "text": text,
                })
            if start + self.chunk_lines >= len(lines):
                break

    def build(self, files: dict[str, str]) -> None:
        """Chunk and embed every file in the repo."""
        self.chunks = []
        for path, content in files.items():
            self._chunk_file(path, content)

        if not self.chunks:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
            return

        vectors = self.embeddings.embed_documents([c["text"] for c in self.chunks])
        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        self._matrix = mat / norms

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top-k chunks most similar to the query (cosine similarity)."""
        if not self.chunks or self._matrix is None or self._matrix.shape[0] == 0:
            return []
        q = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1e-8)
        sims = self._matrix @ q                       # cosine sim against every chunk
        top_idx = np.argsort(-sims)[:k]
        return [{**self.chunks[i], "score": float(sims[i])} for i in top_idx]

    def top_files(self, query: str, k: int = 8, max_files: int = 5) -> list[str]:
        """Collapse the top-k chunk hits down to a ranked list of distinct files."""
        ordered: list[str] = []
        for hit in self.search(query, k=k):
            if hit["path"] not in ordered:
                ordered.append(hit["path"])
            if len(ordered) >= max_files:
                break
        return ordered
