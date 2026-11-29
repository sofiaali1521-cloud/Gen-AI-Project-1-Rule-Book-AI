"""FAISS-backed persistent vector store for study material chunks and metadata."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import settings
from document_processor import TextChunk


class VectorStore:
    """Thread-safe persistent FAISS vector store with metadata and document registry."""

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or settings.VECTOR_DB_DIR
        self.store_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.store_dir / "faiss.index"
        self.vectors_path = self.store_dir / "vectors.npy"
        self.chunks_path = self.store_dir / "chunks.json"
        self.docs_path = self.store_dir / "documents.json"

        self._lock = threading.RLock()
        self.dimension = settings.EMBEDDING_DIMENSION
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.vectors: np.ndarray = np.empty((0, self.dimension), dtype=np.float32)
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)

        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.docs_path.exists():
                try:
                    self.documents = json.loads(self.docs_path.read_text(encoding="utf-8"))
                except Exception:
                    self.documents = {}

            if self.chunks_path.exists():
                try:
                    self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                except Exception:
                    self.chunks = []

            if self.vectors_path.exists() and len(self.chunks) > 0:
                try:
                    loaded_vecs = np.load(str(self.vectors_path)).astype(np.float32)
                    if loaded_vecs.ndim == 2 and loaded_vecs.shape[0] == len(self.chunks):
                        self.dimension = loaded_vecs.shape[1]
                        self.vectors = loaded_vecs
                except Exception:
                    self.vectors = np.empty((0, self.dimension), dtype=np.float32)
                    self.chunks = []

            self._rebuild_index_locked()

    def _rebuild_index_locked(self) -> None:
        self.index = faiss.IndexFlatIP(self.dimension)
        if len(self.vectors) > 0:
            self.index.add(np.ascontiguousarray(self.vectors, dtype=np.float32))

    def _persist_locked(self) -> None:
        self.docs_path.write_text(
            json.dumps(self.documents, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.chunks_path.write_text(
            json.dumps(self.chunks, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        np.save(str(self.vectors_path), self.vectors)
        faiss.write_index(self.index, str(self.index_path))

    def add_document(
        self,
        doc_metadata: dict[str, Any],
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist document metadata, chunk metadata, and embeddings into FAISS."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        if not chunks:
            return

        new_vecs = np.asarray(embeddings, dtype=np.float32)
        if new_vecs.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        with self._lock:
            if new_vecs.shape[1] != self.dimension:
                if len(self.chunks) == 0:
                    self.dimension = new_vecs.shape[1]
                    self.vectors = np.empty((0, self.dimension), dtype=np.float32)
                    self._rebuild_index_locked()
                else:
                    raise ValueError(
                        f"Embedding dimension {new_vecs.shape[1]} does not match index dimension {self.dimension}."
                    )

            doc_id = doc_metadata["id"]
            self.documents[doc_id] = doc_metadata
            for chunk in chunks:
                self.chunks.append(chunk.to_dict())

            if len(self.vectors) == 0:
                self.vectors = new_vecs
            else:
                self.vectors = np.vstack([self.vectors, new_vecs])

            self.index.add(np.ascontiguousarray(new_vecs, dtype=np.float32))
            self._persist_locked()

    def delete_document(self, doc_id: str) -> dict[str, Any] | None:
        """Remove a document and rebuild the FAISS index from remaining chunks."""
        with self._lock:
            removed = self.documents.pop(doc_id, None)
            if removed is None:
                return None

            keep_indices = [i for i, c in enumerate(self.chunks) if c.get("doc_id") != doc_id]
            self.chunks = [self.chunks[i] for i in keep_indices]
            if keep_indices and len(self.vectors) > 0:
                self.vectors = self.vectors[keep_indices]
            else:
                self.vectors = np.empty((0, self.dimension), dtype=np.float32)

            self._rebuild_index_locked()
            self._persist_locked()
            return removed

    def search(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run semantic similarity search, optionally filtered to specific doc_ids."""
        k = top_k or settings.TOP_K_RESULTS
        with self._lock:
            if self.index.ntotal == 0 or not self.chunks:
                return []

            q_vec = np.asarray([query_embedding], dtype=np.float32)
            norm = float(np.linalg.norm(q_vec))
            if norm > 0:
                q_vec = q_vec / norm

            allowed_ids = set(doc_ids) if doc_ids else None
            search_k = self.index.ntotal if allowed_ids else min(k, self.index.ntotal)
            scores, indices = self.index.search(q_vec, search_k)

            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk = dict(self.chunks[idx])
                if allowed_ids is not None and chunk.get("doc_id") not in allowed_ids:
                    continue
                chunk["relevance_score"] = round(float(score), 4)
                results.append(chunk)
                if len(results) >= k:
                    break

            return results

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            docs = list(self.documents.values())
            docs.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
            return docs

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self.documents.get(doc_id)

    def get_document_chunks(self, doc_id: str, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            doc_chunks = [c for c in self.chunks if c.get("doc_id") == doc_id]
            doc_chunks.sort(key=lambda c: c.get("chunk_index", 0))
            return doc_chunks[:limit]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "document_count": len(self.documents),
                "chunk_count": len(self.chunks),
                "embedding_dimension": self.dimension,
                "index_ready": self.index.ntotal > 0,
            }


vector_store = VectorStore()
