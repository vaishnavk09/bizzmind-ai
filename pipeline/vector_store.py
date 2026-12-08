import os
import logging
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Shared embedder across all sessions — the model is loaded once, lazily, and
# reused. Loading it is the single biggest memory cost in the app, so it must
# not happen until a free-text question actually needs semantic retrieval.
_EMBEDDINGS = None


def _get_embeddings():
    """Lazily create the ONNX (fastembed) embedder, once, process-wide.

    fastembed runs the MiniLM model under onnxruntime (~150-250 MB resident),
    rather than PyTorch (~1 GB), which is what kept OOM-ing the instance.
    """
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        from langchain_community.embeddings import FastEmbedEmbeddings
        logger.info("Loading embedding model (fastembed / all-MiniLM-L6-v2)…")
        _EMBEDDINGS = FastEmbedEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _EMBEDDINGS


class VectorStoreManager:
    """
    Hybrid retrieval: dense FAISS + sparse BM25, fused via Reciprocal Rank Fusion (RRF).

    Why hybrid?
    - FAISS/dense embeddings excel at semantic similarity ("products that sell well on weekends").
    - BM25/sparse excels at exact keyword match ("CUST042", "Rice", "2024-03-15").
    - RRF merges both ranked lists so neither signal dominates.

    Memory note: BM25 is built eagerly (pure-Python, cheap). The dense FAISS
    index and the embedding model are built *lazily* — only on the first
    semantic search — so merely loading a dataset or viewing the dashboard
    never pays the embedding-model memory cost.
    """

    def __init__(self, index_path: str = "faiss_index"):
        self.index_path = index_path
        self.vector_store = None          # built lazily
        self._chunks: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._dense_ready = False

    # ------------------------------------------------------------------
    # Build / persist
    # ------------------------------------------------------------------

    def build_store(self, text_chunks: list[str]) -> None:
        """Stash chunks and build the cheap sparse (BM25) index.

        The dense FAISS index is deferred to the first semantic search via
        ``_ensure_dense`` so sessions stay light until RAG is actually used.
        """
        logger.info("Preparing store with %d chunks (BM25 now, FAISS lazily)…", len(text_chunks))
        self._chunks = text_chunks
        tokenised = [c.lower().split() for c in text_chunks]
        self._bm25 = BM25Okapi(tokenised) if text_chunks else None
        self.vector_store = None
        self._dense_ready = False

    def _ensure_dense(self) -> bool:
        """Build and persist the FAISS index on first use. Returns success."""
        if self._dense_ready and self.vector_store is not None:
            return True
        if not self._chunks:
            return False
        try:
            from langchain_community.vectorstores import FAISS
            logger.info("Building FAISS index (%d chunks) on first semantic search…", len(self._chunks))
            self.vector_store = FAISS.from_texts(self._chunks, _get_embeddings())
            os.makedirs(self.index_path, exist_ok=True)
            self.vector_store.save_local(self.index_path)
            self._dense_ready = True
            return True
        except Exception:
            logger.exception("Failed to build FAISS index; falling back to BM25 only.")
            return False

    def load_store(self) -> None:
        """Load a persisted FAISS index (lazy; embeddings created on demand)."""
        if not os.path.exists(self.index_path):
            logger.warning("Index path %s does not exist.", self.index_path)
            return
        try:
            from langchain_community.vectorstores import FAISS
            self.vector_store = FAISS.load_local(
                self.index_path,
                _get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            self._dense_ready = True
            logger.info("FAISS index loaded from %s.", self.index_path)
        except Exception:
            logger.exception("Failed to load FAISS index.")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def similarity_search(self, query: str, k: int = 7) -> list[str]:
        """
        Hybrid search: merges top-k from FAISS and BM25 via RRF, returns top-k unique chunks.
        Builds the dense index lazily on first call; falls back to BM25-only if
        the dense index is unavailable.
        """
        has_dense = self._ensure_dense()

        dense_chunks: list[str] = []
        if has_dense and self.vector_store is not None:
            dense_results = self.vector_store.similarity_search(query, k=k)
            dense_chunks = [r.page_content for r in dense_results]

        if not self._bm25 or not self._chunks:
            return dense_chunks[:k]

        # --- Sparse retrieval ---
        tokens = query.lower().split()
        bm25_scores = self._bm25.get_scores(tokens)
        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:k]
        sparse_chunks = [self._chunks[i] for i in top_bm25_indices]

        if not dense_chunks:
            # Dense unavailable — return BM25 ranking directly.
            return sparse_chunks[:k]

        # --- Reciprocal Rank Fusion ---
        rrf_scores: dict[str, float] = {}
        rrf_k = 60  # standard RRF constant

        for rank, chunk in enumerate(dense_chunks):
            rrf_scores[chunk] = rrf_scores.get(chunk, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, chunk in enumerate(sparse_chunks):
            rrf_scores[chunk] = rrf_scores.get(chunk, 0.0) + 1.0 / (rrf_k + rank + 1)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [chunk for chunk, _ in fused[:k]]
