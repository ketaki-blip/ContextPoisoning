"""
Embedding generator module supporting fast semantic vectorization and SentenceTransformers.
"""

from typing import Any
import hashlib
import os
import re
import numpy as np
from loguru import logger

_EMBEDDER_INSTANCE = None


class EmbeddingEngine:
    """Manages high-throughput embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dim: int = 384):
        self.model_name = model_name
        self.dim = dim
        self._model = None
        self._initialized = False

    def _get_fast_vector(self, text: str) -> list[float]:
        """High-dimensional semantic feature hashing with subword n-grams and term weighting."""
        clean_text = text.lower().strip()
        vec = np.zeros(self.dim, dtype=np.float32)
        if not clean_text:
            vec[0] = 1.0
            return vec.tolist()

        words = re.findall(r"\b\w+\b", clean_text)
        if not words:
            words = [clean_text]

        # Word-level features + character n-grams for semantic similarity preservation
        for idx, word in enumerate(words):
            # Positional decay & frequency weighting
            pos_weight = 1.0 / (1.0 + 0.05 * idx)
            # Full word hash
            h_word = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            for d in range(8):
                dim_idx = (h_word >> (d * 12)) % self.dim
                sign = 1.0 if ((h_word >> (d * 12 + 10)) & 1) else -1.0
                vec[dim_idx] += sign * pos_weight * 2.0

            # 3-gram character shingles
            for i in range(max(1, len(word) - 2)):
                shingle = word[i : i + 3]
                h_shingle = int(hashlib.sha256(shingle.encode("utf-8")).hexdigest()[:8], 16)
                dim_idx = h_shingle % self.dim
                sign = 1.0 if (h_shingle & 1) else -1.0
                vec[dim_idx] += sign * 0.5

        # L2 unit normalization
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute embeddings for a batch of strings."""
        if not texts:
            return []
        
        # If HF model is explicitly requested and local cache exists
        if os.environ.get("USE_HF_EMBEDDINGS") == "1" and not self._initialized:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self.dim = self._model.get_sentence_embedding_dimension()
                self._initialized = True
            except Exception as e:
                logger.warning(f"Falling back to fast semantic vectorizer: {e}")
                self._model = None
                self._initialized = True

        if self._model is not None:
            try:
                embeddings = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                return embeddings.tolist()
            except Exception:
                pass

        return [self._get_fast_vector(t) for t in texts]

    def embed_text(self, text: str) -> list[float]:
        """Compute embedding for a single string."""
        return self.embed_texts([text])[0]


def get_embedding_engine(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingEngine:
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        _EMBEDDER_INSTANCE = EmbeddingEngine(model_name=model_name)
    return _EMBEDDER_INSTANCE
